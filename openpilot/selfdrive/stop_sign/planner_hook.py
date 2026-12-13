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
GO_ACCEL = 0.6  # m/s^2: pulling away after the driver pressed the gas at the sign
GO_LEAD_MIN = 6.0  # m: a car closer than this ahead -> leave it to the model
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
      if self.req.get("go"):
        # the driver pressed the gas at the sign: do not let the model stop again at the same junction,
        # unless something is right in front of us
        lead = sm["radarState"].leadOne
        if lead.status and lead.dRel < GO_LEAD_MIN:
          return a_target, should_stop, False
        return max(a_target, GO_ACCEL if v_ego < 2.0 else min(GO_ACCEL, 0.3)), False, True
      if self.req.get("hold"):
        return min(a_target, HOLD_ACCEL), True, True
      d = float(self.req["dist"])
      if d <= MIN_DIST:
        if v_ego > 0.3:
          return min(a_target, -1.2), should_stop, True
        return min(a_target, -0.6), should_stop or v_ego < 0.1, True  # gentle last creep; standstill logic only once stopped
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
