"""
banrig: slow down before roundabouts, T-junctions (our road ends, only left/right) and stop signs, from
OpenStreetMap + GPS.

Why: the Tesla autopilot ECU reports no line at a roundabout / give-way, the driving model often brakes only ~5 s
before it (route 00000017, Nebojsa roundabout: still 91 km/h 260 m before) and sunnypilot's map controller (SCC-M)
only follows the curvature of the road the car is on.

data/poi_sk.npz is made by tools/make_poi.py from a Geofabrik OSM extract of Slovakia (ODbL, (c) OpenStreetMap
contributors). For every target it holds a "trail": points every 20 m along the road leading to it (up to 450 m; side roads 260 m every 30 m),
each with the travel direction and the distance left to the target. So curves before the target are handled and a
target on a side road / the opposite direction never matches (position within 9 m of the trail and heading within
35 deg).

Output is one more planner candidate (the planner takes the min, so the model / Tesla stop line can always brake
more): a smooth decel to the target speed at the target, then holding it there. Starts when the needed decel
reaches START_DECEL, latched per target, cancelled by gas, released when the target is passed or lost.
"""
import math
import os
import time

import numpy as np

from openpilot.common.swaglog import cloudlog

POI_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "poi_sk.npz")

KIND_RB, KIND_T, KIND_STOP, KIND_EXIT_R, KIND_EXIT_L, KIND_EXIT_LR, KIND_RING_EXIT = 1, 2, 3, 4, 5, 6, 7
EXITS = (KIND_EXIT_R, KIND_EXIT_L, KIND_EXIT_LR, KIND_RING_EXIT)
RIGHT_ONLY = (KIND_EXIT_R, KIND_RING_EXIT)
TARGET_SPEED = {KIND_RB: 35. / 3.6, KIND_T: 20. / 3.6, KIND_STOP: 25. / 3.6,
                KIND_EXIT_R: 22. / 3.6, KIND_EXIT_L: 22. / 3.6, KIND_EXIT_LR: 22. / 3.6, KIND_RING_EXIT: 30. / 3.6}
TARGET_MARGIN = {KIND_RB: 6., KIND_T: 8., KIND_STOP: 2., KIND_EXIT_R: 6., KIND_EXIT_L: 6., KIND_EXIT_LR: 6., KIND_RING_EXIT: 3.}  # m before the OSM node
NAMES = {KIND_RB: "roundabout", KIND_T: "t_junction", KIND_STOP: "stop", KIND_EXIT_R: "exit_r", KIND_EXIT_L: "exit_l",
         KIND_EXIT_LR: "exit_lr", KIND_RING_EXIT: "ring_exit"}

# side roads (kinds 4-6) only count with the blinker on towards them: slow down for the turn, and tell the desire
# helper (modeld) where the turn is, so an early blinker is not a lane change and the turn is planned into the right road
# turn speed by the angle of the side road / T-junction branch on the blinker side (OSM geometry, deg)
TURN_ANGLE_BP = [35., 45., 60., 90., 120., 150.]
TURN_SPEED_V = [45. / 3.6, 40. / 3.6, 32. / 3.6, 22. / 3.6, 17. / 3.6, 14. / 3.6]
TURN_DESIRE_DIST = 35.          # m before the node: sharp turn (>= 75 deg)
TURN_DESIRE_DIST_SHALLOW = 50.  # m: shallow side road (<= 45 deg), taken earlier and faster
RING_EXIT_DESIRE_DIST = 12.     # m: on the ring, exits are close together - only right at the exit
TURN_SHARE_PATH = "/dev/shm/banrig_turn" if os.path.isdir("/dev/shm") else "/tmp/banrig_turn"
TURN_SHARE_MAX_AGE = 0.5  # s
EXIT_MAX_NEED = -1.6      # m/s^2: blinker on too late for a comfortable slow-down -> leave that turn to the driver
OVERTAKE_SPEED = 45. / 3.6
TURN_INFO_MAX = 260.      # m: a turn further ahead does not block a lane change (T-junction at the end of a long road)
OVERTAKE_LEAD = 80.       # m: left blinker above OVERTAKE_SPEED with a lead this close = overtaking, not a turn

START_DECEL = -0.7        # m/s^2: start when the needed decel reaches this (90 -> 35 km/h: ~380 m, 90 -> 20 km/h: ~420 m)
MAX_DECEL = -1.8          # m/s^2
HOLD_ACCEL = 0.4          # m/s^2: max accel while holding the target speed before the target
MIN_SPEED = 3.            # m/s
MAX_GPS_ACC = 12.         # m
MAX_CROSS = 9.            # m off the trail
MAX_ALONG = 16.           # m before / after a trail point (points every 20 m, side-road trails every 30 m)
MAX_HEADING = 35.         # deg
LOST_T = 2.0              # s without a match -> release
CELL = 0.002              # deg grid
SIG_AHEAD = 150.          # m: a DAS light is believed only with an OSM traffic signal this far ahead
SIG_SIDE = 40.            # m
R_EARTH = 6371000.


KEY_MUL = 20000           # lon cells (< 40 deg east), keeps the keys in int32


def _key(lat, lon):
  return (np.floor(lat / CELL).astype(np.int32) * KEY_MUL + np.floor(lon / CELL).astype(np.int32)).astype(np.int32)


class MapPoi:
  def __init__(self, dt, path=POI_PATH):
    self.dt = dt
    self.ok = False
    try:
      d = np.load(path)
      # float32 / int32: ~3 M points stay around 60 MB in plannerd (0.4 m resolution is plenty)
      lat, lon = d["lat"].astype(np.float32), d["lon"].astype(np.float32)
      order = np.argsort(_key(lat, lon), kind="stable")
      self.lat, self.lon = lat[order], lon[order]
      self.brg = np.radians(d["brg"][order].astype(np.float32))
      self.dist = d["dist"][order].astype(np.float32)
      self.kind = d["kind"][order]
      self.tid = d["tid"][order]
      self.keys = _key(self.lat, self.lon)
      self.ang_r = d["ang_r"].astype(np.float32)
      self.ang_l = d["ang_l"].astype(np.float32)
      self.sig_lat = d["sig_lat"].astype(np.float64)
      self.sig_lon = d["sig_lon"].astype(np.float64)
      self.ok = True
    except Exception:
      pass
    self.over = set()      # targets cancelled by gas
    self.exit_seen = set()
    self.err_t = -1e9
    self.blinker = None
    self.lead_d = None
    self.turn = None
    self.log_n = 0
    self.prev_state = "off"
    self.reset()
    self.fix_t = None
    self.fix = None
    self.pos = None        # (lat, lon, bearing) of the last good GPS update

  def reset(self):
    self.target = None     # (tid, kind)
    self.latched = False
    self.lost_t = 0.
    self.d_last = -1.
    self.state = "off"
    self.d = -1.

  def _position(self, gps, v_ego, now):
    """latest fix, moved forward by v_ego since it arrived (GPS 10 Hz, planner 20 Hz)"""
    ts = gps.unixTimestampMillis
    if self.fix is None or ts != self.fix[0]:
      self.fix = (ts, gps.latitude, gps.longitude, gps.bearingDeg)
      self.fix_t = now
    _, lat, lon, b = self.fix
    s = v_ego * min(now - self.fix_t, 1.0)
    br = math.radians(b)
    lat += math.degrees(s * math.cos(br) / R_EARTH)
    lon += math.degrees(s * math.sin(br) / (R_EARTH * math.cos(math.radians(lat))))
    return lat, lon, b

  def match(self, lat, lon, bearing):
    """targets ahead on our road: {tid: (kind, distance_to_target_node)}"""
    k0 = _key(np.array([lat]), np.array([lon]))[0]
    idx = []
    for dk in (-KEY_MUL, 0, KEY_MUL):
      for dl in (-1, 0, 1):
        k = k0 + dk + dl
        a, b = np.searchsorted(self.keys, [k, k + 1])
        if b > a:
          idx.append(np.arange(a, b))
    if not idx:
      return {}
    i = np.concatenate(idx)
    dn = np.radians(lat - self.lat[i]) * R_EARTH
    de = np.radians(lon - self.lon[i]) * R_EARTH * math.cos(math.radians(lat))
    cb, sb = np.cos(self.brg[i]), np.sin(self.brg[i])
    along = dn * cb + de * sb          # + = car is past the trail point, towards the target
    cross = -dn * sb + de * cb
    dh = np.abs((np.degrees(self.brg[i]) - bearing + 180.) % 360. - 180.)
    m = (np.abs(cross) <= MAX_CROSS) & (np.abs(along) <= MAX_ALONG) & (dh <= MAX_HEADING)
    out = {}
    for j, al in zip(i[m], along[m]):
      t = int(self.tid[j])
      dd = self.dist[j] - al
      if t not in out or dd < out[t][1]:
        out[t] = (int(self.kind[j]), dd)
    return out

  def signals_ahead(self, now=None, ahead=SIG_AHEAD, side=SIG_SIDE):
    """True / False: OSM traffic signal ahead of the car within `ahead` m; None: unknown (no map / no recent GPS)"""
    now = time.monotonic() if now is None else now
    if not self.ok or self.pos is None or now - self.pos[3] > 2.0:
      return None
    lat, lon, b, _ = self.pos
    m = (np.abs(self.sig_lat - lat) < 0.003) & (np.abs(self.sig_lon - lon) < 0.004)
    if not m.any():
      return False
    dn = np.radians(self.sig_lat[m] - lat) * R_EARTH
    de = np.radians(self.sig_lon[m] - lon) * R_EARTH * math.cos(math.radians(lat))
    br = math.radians(b)
    along = dn * math.cos(br) + de * math.sin(br)
    cross = -dn * math.sin(br) + de * math.cos(br)
    return bool(np.any((along > -20.) & (along < ahead) & (np.abs(cross) < side)))

  def update_from_sm(self, sm, v_ego, v_cruise, engaged):
    """planner entry: reads the messages itself (one place for the field names, tested against the cereal schema)"""
    try:
      gps_key = 'gpsLocationExternal' if 'gpsLocationExternal' in sm.data else 'gpsLocation'
      cs = sm['carState']
      lead = sm['radarState'].leadOne
      return self.update(sm[gps_key], sm.alive[gps_key], v_ego, v_cruise, cs.gasPressed, engaged,
                         left_blinker=cs.leftBlinker, right_blinker=cs.rightBlinker,
                         lead_d=lead.dRel if lead.present else None)
    except Exception:
      # never silent again (route 00000021: a wrong field name disabled the whole module for a drive)
      now = time.monotonic()
      if now - self.err_t > 60.:
        self.err_t = now
        cloudlog.exception("banrig_mappoi_error")
      return None

  def update(self, gps, gps_ok, v_ego, v_cruise, gas_pressed, engaged, now=None, left_blinker=False, right_blinker=False,
             lead_d=None):
    """returns (accel, False) or None"""
    self.blinker = "L" if left_blinker and not right_blinker else ("R" if right_blinker and not left_blinker else None)
    self.lead_d = lead_d
    self.turn = None
    out = self._update(gps, gps_ok, v_ego, v_cruise, gas_pressed, engaged, now)
    self._log(v_ego, out)
    self._write_turn()
    return out

  def _write_turn(self):
    try:
      tmp = TURN_SHARE_PATH + ".tmp"
      with open(tmp, "w") as f:
        if self.turn is None:
          f.write(f"{time.monotonic():.3f} - -1 0")
        else:
          f.write(f"{time.monotonic():.3f} {self.turn[0]} {self.turn[1]:.1f} {self.turn[2]:.0f}")
      os.replace(tmp, TURN_SHARE_PATH)
    except Exception:
      pass

  def turn_angle(self, tid, side):
    try:
      return float((self.ang_r if side == "R" else self.ang_l)[tid])
    except Exception:
      return 0.

  def vt(self, tid, kind):
    """target speed; for a turn (side road / T-junction with the blinker towards it) by the turn angle"""
    if self.blinker is not None and (kind in EXITS or kind == KIND_T) and kind != KIND_RING_EXIT:
      ang = self.turn_angle(tid, self.blinker)
      if ang > 0.:
        return float(np.interp(ang, TURN_ANGLE_BP, TURN_SPEED_V))
    return TARGET_SPEED[kind]

  def desire_dist(self, tid, kind, side):
    """distance before the junction node from which the turn desire is given"""
    if kind == KIND_RING_EXIT:
      return RING_EXIT_DESIRE_DIST
    ang = self.turn_angle(tid, side)
    return float(np.interp(ang if ang > 0. else 90., [45., 75.], [TURN_DESIRE_DIST_SHALLOW, TURN_DESIRE_DIST]))

  def _filter_turns(self, found, v_ego):
    """side roads only with the blinker towards them; remembers the nearest turn on the blinker side (self.turn)"""
    side = self.blinker
    overtaking = side == "L" and v_ego > OVERTAKE_SPEED and self.lead_d is not None and self.lead_d < OVERTAKE_LEAD
    out = {}
    for t, (kind, d) in found.items():
      if kind in EXITS:
        if side is None or overtaking:
          continue
        if (side == "R" and kind == KIND_EXIT_L) or (side == "L" and kind in RIGHT_ONLY):
          continue
        if t not in self.exit_seen:
          self.exit_seen.add(t)
          de = d - TARGET_MARGIN[kind]
          if (self.vt(t, kind) ** 2 - v_ego ** 2) / (2. * max(de, 1.)) < EXIT_MAX_NEED:
            self.over.add(t)          # too late / too fast for this turn: no braking, driver decides
      out[t] = (kind, d)
      if side is not None and (kind in EXITS or kind == KIND_T) and -TARGET_MARGIN[kind] < d < TURN_INFO_MAX:
        if self.turn is None or d < self.turn[1]:
          self.turn = (side, d, self.desire_dist(t, kind, side))
    return out

  def _log(self, v_ego, out):
    # error-level events are kept in the uploaded qlog: state changes, and every 0.5 s while braking
    self.log_n += 1
    if self.state != self.prev_state or (out is not None and self.log_n >= 10):
      try:
        cloudlog.event("banrig_mappoi", error=True, state=self.state, kind=NAMES.get(self.target[1], "") if self.target else "",
                       d=round(float(self.d), 1), v=round(float(v_ego), 2), a=round(float(out[0]), 2) if out is not None else 0.)
      except Exception:
        pass
      self.log_n = 0
    self.prev_state = self.state

  def _update(self, gps, gps_ok, v_ego, v_cruise, gas_pressed, engaged, now):
    now = time.monotonic() if now is None else now
    self.state, self.d = "off", -1.
    if not self.ok:
      return None
    found = None
    try:
      if gps_ok and gps.hasFix and gps.horizontalAccuracy <= MAX_GPS_ACC and v_ego >= MIN_SPEED:
        lat, lon, b = self._position(gps, v_ego, now)
        self.pos = (lat, lon, b, now)
        found = self.match(lat, lon, b)
    except Exception:
      return None
    if found is not None:
      self.over &= set(found)
      self.exit_seen &= set(found)
      found = self._filter_turns(found, v_ego)    # also when not engaged: the turn info is for steering too
    if not engaged:
      self.over.clear()
      self.exit_seen.clear()
      self.reset()
      return None
    if found is None:
      return self._hold_or_none(v_ego)

    if self.latched and self.target[0] in found:
      kind, d = found[self.target[0]]
      self.lost_t = 0.
    else:
      if self.latched and self.d_last > 15.:     # lost before the target (GPS jump): hold a moment
        self.lost_t += self.dt
        if self.lost_t < LOST_T:
          return self._hold_or_none(v_ego)
      self.reset()
      if not found:
        return None
      # nearest target ahead; when several, the one needing the hardest decel
      best = None
      for t, (kind, d) in found.items():
        if t in self.over:
          continue
        de = d - TARGET_MARGIN[kind]
        if de < -TARGET_MARGIN[kind]:
          continue
        need = (self.vt(t, kind) ** 2 - v_ego ** 2) / (2. * max(de, 1.))
        if best is None or need < best[0]:
          best = (need, t, kind, d)
      if best is None:
        return None
      self.target = (best[1], best[2])
      kind, d = best[2], best[3]

    self.d = self.d_last = d
    de = d - TARGET_MARGIN[kind]
    if de < -TARGET_MARGIN[kind]:          # passed
      self.state = "passed"
      self.latched = False
      return None
    if gas_pressed:
      self.over.add(self.target[0])
    if self.target[0] in self.over:
      self.state = "override"
      self.latched = False
      return None
    vt = self.vt(self.target[0], kind)
    if v_cruise <= vt:
      return None
    # comfortable braking curve to the target: above it brake, just below it limit acceleration, else nothing
    v_allow = math.sqrt(vt * vt - 2. * START_DECEL * max(de, 0.))
    if v_ego >= v_allow:
      self.latched = True
      self.state = "slow"
      if v_ego > vt:
        return max((vt * vt - v_ego * v_ego) / (2. * max(de, 1.)), MAX_DECEL), False
      return self._hold_or_none(v_ego)
    if v_ego > v_allow - 1.5:
      self.state = "limit"
      return float(np.clip((v_allow - v_ego) * 0.5, 0., HOLD_ACCEL)), False
    self.state = "armed"
    return None

  def _hold_or_none(self, v_ego):
    if not self.latched or self.target is None or self.target[0] in self.over:
      return None
    self.state = "hold"
    vt = self.vt(self.target[0], self.target[1])
    return float(np.clip((vt - v_ego) * 0.8, -0.5, HOLD_ACCEL)), False


def read_turn():
  """for the desire helper: ('L' | 'R', distance m, desire distance m) of the map turn on the blinker side, or None"""
  try:
    with open(TURN_SHARE_PATH) as f:
      t, side, d, ang = f.read().split()
    if time.monotonic() - float(t) > TURN_SHARE_MAX_AGE or side == "-":
      return None
    return side, float(d), float(ang)
  except Exception:
    return None
