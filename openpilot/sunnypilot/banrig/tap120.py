"""
banrig: three-finger tap on the Tesla screen = "set 120" on the cruise scroll wheel.

card (DasMonitor) watches UI_status2 (0x3DF, vehicle bus) UI_activeTouchPoints and stores the time of every
three-finger tap in /dev/shm. The sunnypilot longitudinal planner reads it: a tap while the cruise has a set speed
switches a virtual set speed of 120 km/h on (Speed Limit Assist confirms, the car follows the speed limits up to 120),
the next tap switches it off, moving the scroll wheel (a different set speed) switches it off as well.
The Tesla display keeps showing the wheel's set speed.
Needs the MADS screen button on 4 or 5 fingers (with 3 fingers the panda would toggle steering on the tap).
"""
import os
import time

TAP_PATH = "/dev/shm/banrig_tap" if os.path.isdir("/dev/shm") else "/tmp/banrig_tap"
TAP_FINGERS = 3
TAP_MAX_AGE = 1.0          # s, a tap older than this when first seen is ignored (e.g. from before a restart)
VIRTUAL_SET_KPH = 120.
CLUSTER_VALID = (1., 250.)  # km/h, outside = cruise unset / unavailable


def write_tap():
  tmp = TAP_PATH + ".tmp"
  with open(tmp, "w") as f:
    f.write(f"{time.monotonic():.6f}")
  os.replace(tmp, TAP_PATH)


def read_tap():
  try:
    with open(TAP_PATH) as f:
      return float(f.read())
  except Exception:
    return None


class TapDetector:
  """card side: rising edge of exactly TAP_FINGERS touch points"""
  def __init__(self):
    self.prev = 0

  def update(self, touch_points):
    if touch_points == TAP_FINGERS and self.prev != TAP_FINGERS:
      try:
        write_tap()
      except Exception:
        pass
    self.prev = touch_points


class VirtualSetSpeed:
  """planner side"""
  def __init__(self):
    self.active = False
    self.ref_kph = 0.
    self.last_tap = read_tap()

  def update(self, cluster_kph, v_cruise, now=None):
    """cluster_kph: Tesla set speed [km/h], v_cruise: planner cruise speed [m/s] -> (cluster_kph, v_cruise)"""
    now = time.monotonic() if now is None else now
    valid = CLUSTER_VALID[0] < cluster_kph < CLUSTER_VALID[1]

    tap = read_tap()
    if tap is not None and tap != self.last_tap:
      self.last_tap = tap
      if now - tap < TAP_MAX_AGE and valid:
        self.active = not self.active
        self.ref_kph = cluster_kph

    # scroll wheel moved to another set speed -> back to normal (unset / cancelled cruise does not count)
    if self.active and valid and abs(cluster_kph - self.ref_kph) >= 1.:
      self.active = False

    if self.active and valid:
      return VIRTUAL_SET_KPH, (VIRTUAL_SET_KPH / 3.6 if v_cruise > 0.1 else v_cruise)  # keep forceDecel (0)
    return cluster_kph, v_cruise
