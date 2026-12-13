"""Stop sign stop in the longitudinal planner.

stopsign_shadowd publishes customReservedRawData0 = {"dist": m, "hold": bool} (~20 Hz) while it wants a stop:
  dist: metres until the front bumper is 1 m before the intersection edge (Tesla's stop line, else the sign)
  hold: the car has stopped there; keep it stopped until the driver presses the gas.
This only ever adds braking (the planner takes the minimum), never more than MAX_DECEL, and only while the message is
fresh. Gas, brake or disengaging cancels it in the usual way (and stopsign_shadowd then stops publishing).
"""
import json
import time

MAX_DECEL = 2.5  # m/s^2
HOLD_ACCEL = -1.0  # m/s^2 while standing at the sign
STALE = 0.3  # s
MIN_DIST = 0.4  # m
GAIN = 1.1  # brake a bit more than needed early, so the deceleration eases off towards the stop


class StopSignHook:
  def __init__(self):
    self.req = None
    self.t = 0.0

  def apply(self, sm, v_ego: float, a_target: float, should_stop: bool):
    try:
      if sm.updated["customReservedRawData0"]:
        self.req = json.loads(bytes(sm["customReservedRawData0"]))
        self.t = time.monotonic()
      if self.req is None or time.monotonic() - self.t > STALE:
        return a_target, should_stop, False
      if self.req.get("hold"):
        return min(a_target, HOLD_ACCEL), True, True
      d = float(self.req["dist"])
      if d <= MIN_DIST:
        return min(a_target, -1.2 if v_ego > 0.3 else HOLD_ACCEL), True, True
      a_need = v_ego * v_ego / (2.0 * d)
      if a_need < 0.2:
        return a_target, should_stop, False  # far enough: leave it to the model
      a_stop = -min(GAIN * a_need, MAX_DECEL)
      if v_ego < 1.0:
        a_stop = max(a_stop, -0.8)  # the last metre: ease in, the stop/hold logic finishes it
      stop = should_stop or (v_ego < 0.5 and d < 2.0)
      return min(a_target, a_stop), stop, a_stop < a_target
    except Exception:
      return a_target, should_stop, False
