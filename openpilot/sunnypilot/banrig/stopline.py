"""
banrig: brake for the stop line / traffic light the Tesla autopilot ECU reports on CAN 0x25D (DAS_road).

card (DasMonitor) writes the latest DAS_road values to a small file in /dev/shm, the longitudinal planner reads it
and adds one more accel candidate (the planner takes the minimum of all candidates, so this can only slow down):

  * stop line without a traffic light (stop sign, give way, turn): slow smoothly to SLOW_SPEED SLOW_MARGIN before the line, hold it
    there until the driver presses gas or the line is passed. Never stops.
  * steady red light (RED_STEADY_T, see below): stop smoothly before the line. Only if it can be done with <= RED_COMMIT_DECEL when the light
    is first seen (a late yellow is driven through, like a driver would). Released by green or gas.
  * steady green light: nothing.
Gas pressed cancels it for the current line.
  * red / yellow with no traffic signal on the map ahead (map_poi): flashing beacon at a pedestrian crossing -> nothing.
"""
import os
import time

SHARE_PATH = "/dev/shm/banrig_das" if os.path.isdir("/dev/shm") else "/tmp/banrig_das"
SHARE_MIN_DT = 0.1        # s, write rate limit in card
SHARE_MAX_AGE = 1.0       # s, older data is ignored by the planner

NO_LINE = 127.0           # m, DAS_stopLineDist 127.5 = nothing ahead
NONE, RED, GREEN, YELLOW = 0, 1, 2, 3

SLOW_SPEED = 30. / 3.6    # m/s at a stop line without light
SLOW_MARGIN = 10.         # m, reach SLOW_SPEED this far before the line
SLOW_START = -1.0         # m/s^2, start slowing when the needed decel reaches this (50 km/h: ~70 m before the line)
SLOW_MAX_DECEL = -1.5     # m/s^2
# once started, slowing is latched for the line: the first version re-decided every cycle and toggled between
# braking and cruise acceleration (+1.0) at the threshold, which jerked 3x before every line

STOP_MARGIN = 2.0         # m, stop this much before the reported line
STOP_GAIN = 1.1
RED_COMMIT_DECEL = -2.0   # m/s^2, red/yellow first seen needing more than this -> drive through
RED_MAX_DECEL = -2.2      # m/s^2
# red stop: only a steady red starts a stop. At night (flashing yellow) DAS reported red only in short bursts
# (<= 1.0 s, routes 00000010 / 00000013) and yellow up to 6.5 s, in daylight a real red was steady for 6-64 s
# (route 00000014). Yellow never starts a stop (the red that follows does, if it can be done comfortably).
RED_STOP_ENABLED = True
RED_STEADY_T = 2.0        # s of uninterrupted red before a stop is started
GREEN_RELEASE_T = 0.5     # s of steady green to release a stop
LINE_LOST_T = 1.0         # s without line -> next line is a new episode; shorter dropouts are bridged by dead reckoning
LINE_CONFIRM_T = 0.5      # s the line must be reported before slowing starts (0.2 s bursts 110-125 m ahead, route 18)
JUMP_M = 8.               # m: a reported distance this far off the dead-reckoned one ...
JUMP_T = 0.5              # s: ... is ignored unless it persists (DAS 48 -> 20 -> 39 m at a stop line, route 18)


def write_share(color, stop_m):
  tmp = SHARE_PATH + ".tmp"
  with open(tmp, "w") as f:
    f.write(f"{time.monotonic():.3f} {int(color)} {float(stop_m):.1f}")
  os.replace(tmp, SHARE_PATH)


def read_share():
  try:
    with open(SHARE_PATH) as f:
      t, color, stop_m = f.read().split()
    if time.monotonic() - float(t) > SHARE_MAX_AGE:
      return None
    return int(color), float(stop_m)
  except Exception:
    return None


class StopLinePlanner:
  def __init__(self, dt):
    self.dt = dt
    self.reset_episode()
    self.state = "none"

  def reset_episode(self):
    self.overridden = False
    self.light_seen = False
    self.red = False           # committed to stop for red / yellow
    self.red_skipped = False   # red / yellow seen too late, driving through
    self.green_t = 0.
    self.red_t = 0.
    self.slowing = False
    self.beacon = False        # light reported without a traffic signal on the map (flashing crossing beacon)
    self.plain_t = 0.          # s the line was reported without any light (stop / give way line)
    self.d_est = None          # m to the line, dead-reckoned between DAS reports
    self.line_t = 0.           # s the line was reported in this episode
    self.no_line_t = 0.
    self.jump_t = 0.

  def _track(self, dist, v_ego):
    """distance to the line, robust to DAS dropouts (flashing) and jumps. None: no line episode."""
    pred = None if self.d_est is None else self.d_est - v_ego * self.dt
    if dist >= NO_LINE:
      self.no_line_t += self.dt
      if self.no_line_t > LINE_LOST_T or pred is None or pred < -5.:
        self.reset_episode()
        return None
      self.d_est = pred
      return pred
    self.no_line_t = 0.
    self.line_t += self.dt
    if pred is not None and abs(dist - pred) > JUMP_M:
      self.jump_t += self.dt
      if self.jump_t < JUMP_T:
        self.d_est = pred
        return pred
      if dist > pred + 15.:      # a new line further away
        slowing, light_seen = self.slowing, self.light_seen
        self.reset_episode()
        self.line_t = self.dt
        if slowing:                # already slowing (crossing line, then the signal's line behind it): keep on, now to
          self.slowing = True      # the new line, instead of a 0.6 s release (Galanta, route 00000020)
          self.light_seen = light_seen
          self.line_t = LINE_CONFIRM_T
    self.jump_t = 0.
    self.d_est = dist
    return dist

  def update(self, das, v_ego, v_cruise, gas_pressed, engaged, signals_ahead=None):
    """returns (accel, should_stop) or None. signals_ahead: OSM traffic signal ahead (True/False), None = unknown"""
    self.state = "none"
    if das is None or not engaged:
      self.reset_episode()
      return None
    color, raw_dist = das
    dist = self._track(raw_dist, v_ego)
    if dist is None:
      return None
    if raw_dist >= NO_LINE:
      color = NONE               # dropout: keep going on the estimate, no new light information

    if gas_pressed:
      self.overridden = True
    if self.overridden:
      self.state = "override"
      return None

    # red / yellow where the map has no traffic signal: flashing beacon at a crossing (or a misread) -> leave it
    # to the model. Sered / Dolna Streda, route 00000018: blinking yellow / 0.2 s red bursts, braked on every blink.
    if raw_dist < NO_LINE and color == NONE and not self.light_seen:
      self.plain_t += self.dt
    if color != NONE and color != GREEN and signals_ahead is False:
      if self.plain_t >= LINE_CONFIRM_T:
        color = NONE             # a confirmed stop line (stop sign): keep slowing for it, ignore the "light"
      else:
        self.beacon = True
    if self.beacon:
      self.state = "beacon"
      return None

    d_eff = max(dist - STOP_MARGIN, 0.1)
    a_stop = -v_ego ** 2 / (2. * d_eff)

    # light state, latched against the colour flicker DAS reports
    if color != NONE:
      self.light_seen = True
    if color == GREEN:
      self.green_t += self.dt
      if self.green_t >= GREEN_RELEASE_T:
        self.red = self.red_skipped = False
    elif color != NONE:            # red, yellow, 4 (red+yellow)
      self.green_t = 0.
    if color == RED:
      self.red_t += self.dt
    elif raw_dist < NO_LINE:
      self.red_t = 0.
    if RED_STOP_ENABLED and self.red_t >= RED_STEADY_T and not self.red and not self.red_skipped:
      if a_stop >= RED_COMMIT_DECEL:
        self.red = True
      else:
        self.red_skipped = True    # too late for a comfortable stop: leave it to the model / driver

    if self.red:
      self.state = "red"
      if v_ego < 0.5 and d_eff < 3.:
        return -0.5, True
      if d_eff > 3. and v_ego < 2.:          # stopped short: creep on to the line
        return min(0.3, 0.5 * (2. - v_ego)), False
      return max(STOP_GAIN * a_stop, RED_MAX_DECEL), False

    if self.light_seen and self.green_t >= GREEN_RELEASE_T:
      return None                            # steady green: leave it to the model / driver

    # stop line without light: slow to SLOW_SPEED and hold it
    if v_cruise <= SLOW_SPEED:
      return None
    if v_ego > SLOW_SPEED + 0.3:
      a_req = (SLOW_SPEED ** 2 - v_ego ** 2) / (2. * max(dist - SLOW_MARGIN, 1.))
      if not self.slowing and (a_req > SLOW_START or self.line_t < LINE_CONFIRM_T):
        return None
      self.slowing = True
      self.state = "slow"
      return max(a_req, SLOW_MAX_DECEL), False
    if not self.slowing:
      return None
    self.state = "hold"
    return min(0.5, max(-0.5, 0.5 * (SLOW_SPEED - v_ego))), False
