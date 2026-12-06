"""
banrig: learned speed limit sign memory.

The car (Tesla) reports a new, lower speed limit exactly when it passes the sign. We remember
that place together with the driving direction. On the next pass in the same direction the
speed limit resolver gets the lower limit ANTICIPATE_DIST metres before the sign, so the
car starts slowing down before the village instead of braking hard at the sign.
Works where the offline map has no speed limits.
"""
import json
import math
import os
import time

EARTH_R = 6371000.
ANTICIPATE_DIST = 200.   # m before the sign to start slowing down
MATCH_DIST = 40.         # m, same sign if closer than this (and same direction)
MATCH_BEARING = 40.      # deg
APPROACH_BEARING = 35.   # deg, max difference between our heading and the sign's direction
MAX_CROSS_TRACK = 35.    # m, sign must be this close to our straight-line path
MIN_DROP = 4. / 3.6      # m/s, ignore smaller changes
MAX_SIGNS = 3000

# signs learned from Marcel's drives 2.-4.12.2026 (Vahovce, Dolna Streda, Sered, ...)
SEED_SIGNS = [
  {"lat": 48.26043, "lon": 17.760736, "brg": 320.4, "lim": 13.889},
  {"lat": 48.265215, "lon": 17.754701, "brg": 321.1, "lim": 8.333},
  {"lat": 48.267133, "lon": 17.749617, "brg": 200.9, "lim": 8.333},
  {"lat": 48.261197, "lon": 17.746246, "brg": 198.8, "lim": 19.444},
  {"lat": 48.23181, "lon": 17.73083, "brg": 164.6, "lim": 16.667},
  {"lat": 48.235986, "lon": 17.731137, "brg": 25.3, "lim": 19.444},
  {"lat": 48.262673, "lon": 17.747111, "brg": 20.5, "lim": 13.889},
  {"lat": 48.26668, "lon": 17.751541, "brg": 136.1, "lim": 8.333},
  {"lat": 48.253761, "lon": 17.774376, "brg": 110.3, "lim": 13.889},
  {"lat": 48.288882, "lon": 17.727839, "brg": 353.6, "lim": 8.333},
  {"lat": 48.290718, "lon": 17.728867, "brg": 352.4, "lim": 8.333},
  {"lat": 48.308536, "lon": 17.726427, "brg": 4.6, "lim": 13.889},
  {"lat": 48.322403, "lon": 17.726097, "brg": 17.1, "lim": 13.889},
  {"lat": 48.33281, "lon": 17.729133, "brg": 18.8, "lim": 13.889},
  {"lat": 48.372662, "lon": 17.740985, "brg": 36.0, "lim": 13.889},
  {"lat": 48.384743, "lon": 17.752661, "brg": 33.3, "lim": 13.889},
  {"lat": 48.422892, "lon": 17.765517, "brg": 7.3, "lim": 13.889},
  {"lat": 48.438995, "lon": 17.767739, "brg": 1.0, "lim": 13.889},
  {"lat": 48.464028, "lon": 17.764771, "brg": 9.4, "lim": 19.444},
  {"lat": 48.471825, "lon": 17.773584, "brg": 36.2, "lim": 13.889},
  {"lat": 48.513865, "lon": 17.795948, "brg": 9.3, "lim": 19.444},
  {"lat": 48.522468, "lon": 17.79733, "brg": 5.7, "lim": 13.889},
  {"lat": 48.545004, "lon": 17.804264, "brg": 27.4, "lim": 19.444},
  {"lat": 48.571938, "lon": 17.80966, "brg": 10.5, "lim": 19.444},
  {"lat": 48.57275, "lon": 17.810166, "brg": 32.2, "lim": 13.889},
  {"lat": 48.584108, "lon": 17.815243, "brg": 195.0, "lim": 5.556},
  {"lat": 48.553452, "lon": 17.81064, "brg": 198.8, "lim": 19.444},
  {"lat": 48.525922, "lon": 17.797713, "brg": 184.3, "lim": 13.889},
  {"lat": 48.516022, "lon": 17.796281, "brg": 185.9, "lim": 19.444},
  {"lat": 48.484989, "lon": 17.783871, "brg": 201.7, "lim": 13.889},
  {"lat": 48.469694, "lon": 17.770829, "brg": 223.5, "lim": 19.444},
  {"lat": 48.453848, "lon": 17.762524, "brg": 209.3, "lim": 13.889},
  {"lat": 48.435483, "lon": 17.767666, "brg": 149.1, "lim": 19.444},
  {"lat": 48.435093, "lon": 17.768783, "brg": 172.4, "lim": 13.889},
  {"lat": 48.390472, "lon": 17.757638, "brg": 201.6, "lim": 13.889},
  {"lat": 48.385955, "lon": 17.753854, "brg": 216.7, "lim": 8.333},
  {"lat": 48.38126, "lon": 17.749166, "brg": 210.5, "lim": 13.889},
  {"lat": 48.339524, "lon": 17.729243, "brg": 174.8, "lim": 13.889},
  {"lat": 48.331104, "lon": 17.728229, "brg": 198.7, "lim": 13.889},
  {"lat": 48.314424, "lon": 17.726566, "brg": 171.5, "lim": 13.889},
  {"lat": 48.305906, "lon": 17.726406, "brg": 171.7, "lim": 13.889},
  {"lat": 48.288958, "lon": 17.737864, "brg": 119.2, "lim": 8.333},
  {"lat": 48.267047, "lon": 17.751216, "brg": 145.0, "lim": 8.333},
  {"lat": 48.28325, "lon": 17.729842, "brg": 238.0, "lim": 8.333},
  {"lat": 48.263644, "lon": 17.714818, "brg": 203.2, "lim": 19.444},
  {"lat": 48.262596, "lon": 17.71415, "brg": 202.9, "lim": 13.889},
  {"lat": 48.2583, "lon": 17.744875, "brg": 27.6, "lim": 19.444},
  {"lat": 48.252967, "lon": 17.777515, "brg": 110.3, "lim": 8.333},
  {"lat": 48.20156, "lon": 17.763426, "brg": 245.4, "lim": 13.889},
  {"lat": 48.198831, "lon": 17.754424, "brg": 246.2, "lim": 13.889},
  {"lat": 48.193726, "lon": 17.751674, "brg": 175.6, "lim": 19.444},
  {"lat": 48.192446, "lon": 17.751455, "brg": 197.8, "lim": 13.889},
  {"lat": 48.178961, "lon": 17.735816, "brg": 248.9, "lim": 19.444},
  {"lat": 48.1784, "lon": 17.732398, "brg": 260.7, "lim": 13.889},
  {"lat": 48.177016, "lon": 17.729643, "brg": 169.2, "lim": 13.889},
  {"lat": 48.17605, "lon": 17.729956, "brg": 166.5, "lim": 13.889},
  {"lat": 48.148397, "lon": 17.754644, "brg": 149.2, "lim": 19.444},
  {"lat": 48.133863, "lon": 17.763498, "brg": 127.4, "lim": 19.444},
  {"lat": 48.227772, "lon": 17.732531, "brg": 345.6, "lim": 19.444},
  {"lat": 48.228222, "lon": 17.732366, "brg": 346.5, "lim": 13.889},
  {"lat": 48.204283, "lon": 17.743818, "brg": 151.9, "lim": 19.444},
  {"lat": 48.199505, "lon": 17.749207, "brg": 136.0, "lim": 13.889},
  {"lat": 48.198038, "lon": 17.751822, "brg": 65.5, "lim": 19.444},
]


def _default_path() -> str:
  for d in ("/data", os.path.expanduser("~/.comma")):
    if os.path.isdir(d) and os.access(d, os.W_OK):
      return os.path.join(d, "banrig_speed_limit_signs.json")
  return "/tmp/banrig_speed_limit_signs.json"


def _local_xy(lat0, lon0, lat, lon):
  x = math.radians(lon - lon0) * EARTH_R * math.cos(math.radians(lat0))
  y = math.radians(lat - lat0) * EARTH_R
  return x, y


def _bearing_diff(a, b):
  return abs((a - b + 180.) % 360. - 180.)


class SpeedLimitSignMemory:
  def __init__(self, path: str | None = None, seed: list | None = None):
    self.path = path or _default_path()
    self.signs: list[dict] = []
    self._prev_car_limit = 0.
    self._dirty = False
    self._last_save = 0.
    self._load()
    for s in (SEED_SIGNS if seed is None else seed):
      if not any(_bearing_diff(x["brg"], s["brg"]) < MATCH_BEARING and math.hypot(*_local_xy(x["lat"], x["lon"], s["lat"], s["lon"])) < MATCH_DIST
                 for x in self.signs):
        self.signs.append(dict(s, n=1))

  # ---------- persistence ----------
  def _load(self):
    try:
      with open(self.path) as f:
        data = json.load(f)
      self.signs = [s for s in data.get("signs", []) if all(k in s for k in ("lat", "lon", "brg", "lim"))]
    except Exception:
      self.signs = []

  def save(self, force: bool = False):
    now = time.monotonic()
    if not self._dirty or (not force and now - self._last_save < 30.):
      return
    try:
      tmp = self.path + ".tmp"
      with open(tmp, "w") as f:
        json.dump({"version": 1, "signs": self.signs}, f)
      os.replace(tmp, self.path)
      self._dirty = False
      self._last_save = now
    except Exception:
      pass

  # ---------- learning ----------
  def _add(self, lat, lon, brg, lim, prev, save=True):
    for s in self.signs:
      x, y = _local_xy(s["lat"], s["lon"], lat, lon)
      if math.hypot(x, y) < MATCH_DIST and _bearing_diff(s["brg"], brg) < MATCH_BEARING:
        n = min(s.get("n", 1), 9)
        s["lat"] = (s["lat"] * n + lat) / (n + 1)
        s["lon"] = (s["lon"] * n + lon) / (n + 1)
        s["lim"] = lim
        s["prev"] = prev
        s["n"] = n + 1
        self._dirty = self._dirty or save
        return
    self.signs.append({"lat": lat, "lon": lon, "brg": brg, "lim": lim, "prev": prev, "n": 1})
    if len(self.signs) > MAX_SIGNS:
      self.signs.pop(0)
    self._dirty = self._dirty or save

  @staticmethod
  def gps_ok(gps) -> bool:
    try:
      # no wall-clock check here: the device clock may be off when there is no internet
      return bool(gps.hasFix) and 0. < gps.horizontalAccuracy < 25. and gps.speed > 3. and abs(gps.latitude) > 1.
    except Exception:
      return False

  def learn(self, car_limit: float, v_ego: float, gps, gps_valid: bool):
    prev = self._prev_car_limit
    if car_limit > 0.:
      if prev > 0. and car_limit < prev - MIN_DROP and v_ego > 4. and gps_valid:
        self._add(gps.latitude, gps.longitude, gps.bearingDeg, car_limit, prev)
      self._prev_car_limit = car_limit
    self.save()

  # ---------- lookup ----------
  def lookup(self, lat, lon, bearing, current_limit, v_ego, max_dist=ANTICIPATE_DIST):
    """Nearest remembered lower limit ahead on our path: (limit m/s, distance m, sign) or (0, 0, None)."""
    best = (0., 0., None)
    best_d = max_dist + 1.
    hr = math.radians(bearing)
    hx, hy = math.sin(hr), math.cos(hr)
    for s in self.signs:
      if s["lim"] >= current_limit - 0.5 or s["lim"] >= v_ego:
        continue
      if _bearing_diff(s["brg"], bearing) > APPROACH_BEARING:
        continue
      x, y = _local_xy(lat, lon, s["lat"], s["lon"])
      along = x * hx + y * hy
      cross = abs(x * hy - y * hx)
      if 0. < along <= max_dist and cross < MAX_CROSS_TRACK and along < best_d:
        best_d = along
        best = (s["lim"], along, s)
    return best

  def forget(self, sign) -> None:
    """The car did not confirm a remembered sign (removed, temporary or misread): drop it."""
    try:
      self.signs.remove(sign)
      self._dirty = True
      self.save(force=True)
    except ValueError:
      pass

  @staticmethod
  def passed(sign, lat, lon, bearing) -> bool:
    """True when we are clearly past the sign on its road, in its direction."""
    hr = math.radians(bearing)
    x, y = _local_xy(lat, lon, sign["lat"], sign["lon"])
    along = x * math.sin(hr) + y * math.cos(hr)
    cross = abs(x * math.cos(hr) - y * math.sin(hr))
    return along < -60. and cross < MAX_CROSS_TRACK and _bearing_diff(sign["brg"], bearing) < APPROACH_BEARING
