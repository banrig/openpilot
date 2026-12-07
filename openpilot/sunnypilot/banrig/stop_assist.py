"""
banrig: stop assist - earlier, smoother braking when the driving model plans to stop (red light, stop line, stop sign).

Ported from eyezenheim2/openpilot (planted_steering2, selfdrive/controls/lib/stop_line_assist.py, MIT) and adapted to
this Tesla fork:
  * our planner uses the model's own accel only when it wants to stop or for curves, and the model's action often
    brakes late and hard (logs: -0.4 -> -2.9 m/s^2 within ~3 s). The model's *plan* (modelV2 velocity / position)
    already shows the stop much earlier, so this brakes along the plan: aim ~5 m short of the model's stop point,
    steady braking, tapered tail over the last ~11 km/h (no jab at walking pace), never past the model's own point.
  * rolling stop -> full stop at a stop sign is confirmed by the Tesla autopilot ECU's stop line (CAN 0x25D,
    DAS_stopLineDist, via stopline.read_share) close to where the model slows, instead of Honda's sign recognition.
  * no Experimental-mode requirement, no reference-model matching, no params.
Only ever adds braking: it is one more candidate in the planner's min(). Gas, a lead car before the stop or
disengaging cancels it. Any internal error disables it for the drive.
"""
import numpy as np

from openpilot.common.swaglog import cloudlog

STOP_V = 0.3            # m/s: model speed treated as a planned full stop
STOP_FRACTION = 0.90    # aim for 90% of the model's stopping distance ...
STOP_MARGIN = 4.5       # ... minus this: ~5 m short of the model's stop (it tends to stop past the line)
MIN_TARGET_DIST = 0.3   # m
MIN_SPEED = 1.0         # m/s: below this the normal stopping logic finishes a full-stop plan
ENGAGE_DECEL = -0.6     # m/s^2: full-stop trigger only when the required decel is at least this firm
LIGHT_COMFORT_DECEL = 1.6  # m/s^2: the margin short of the model is only pursued up to this
LIGHT_HARD_GAP = 1.0    # m: always stop at least this far before the model's own stop point

ROLL_V = 2.6            # m/s: planned minimum speed that counts as a rolling stop
ROLL_MAX_DIST = 35.0    # m
ROLL_MIN_DIST = 2.0     # m
ROLL_SPEED = (3.0, 12.0)  # m/s: our speed range for the rolling-stop trigger
# rolling stop -> full stop is off: in the first rlog replay (00000013) it fired at every give-way line the driver
# rolled through at ~10 km/h (Tesla reports those lines too and cannot tell STOP from give way)
SIGN_STOP_ENABLED = False
SIGN_LINE_MATCH = 10.0  # m: Tesla's stop line must be this close to the model's slow point to confirm a stop sign
HOLD_TIME = 1.0         # s at standstill before handing back to the model
COOLDOWN_DIST = 15.0    # m to travel after a stop-sign stop before another can trigger
STANDSTILL_V = 0.15     # m/s
HOLD_ACCEL = -1.0       # m/s^2 while holding at the stop
OVERSHOOT_RELEASE = 3.0  # m past the latched stop and still moving: let go (don't stop mid-intersection)
LATCH_TIMEOUT = 10.0    # s
SIGN_COMFORT_DECEL = 2.2
SIGN_SLOW_POINT_GAP = 1.0
SIGN_STOP_FRACTION = 0.95
SIGN_STOP_MARGIN = 2.25

A_MIN = -3.0
A_MIN_BP_V = [2.0, 4.0, 8.0]
A_MIN_V = [-1.8, -2.2, A_MIN]
JERK = 2.5              # m/s^3: how fast the command may firm up
RELEASE_JERK = 4.0      # m/s^3: how fast it may let go
LEAD_CLEARANCE = 5.0    # m: a lead within stop point + this means the stop is for the lead (the MPC handles it)
TAIL_V = 3.0            # m/s
TAIL_A = (0.7, 1.6)     # m/s^2 of braking at standstill, at TAIL_V
_TAIL_K = (TAIL_A[1] - TAIL_A[0]) / TAIL_V
NO_LINE = 127.0


def _floor(v_ego):
  return float(np.interp(v_ego, A_MIN_BP_V, A_MIN_V))


def _tail_a(v):
  return TAIL_A[0] + _TAIL_K * v


def _tail_dist(v):
  v = min(max(v, 0.0), TAIL_V)
  return v / _TAIL_K - TAIL_A[0] / _TAIL_K ** 2 * float(np.log1p(_TAIL_K * v / TAIL_A[0]))


def _stop_decel(v_ego, remaining):
  """Accel to stop at `remaining` m: steady braking down to TAIL_V, then the tapered tail."""
  remaining = max(remaining, MIN_TARGET_DIST)
  if v_ego > TAIL_V:
    room = remaining - _tail_dist(TAIL_V)
    if room > 0.5:
      a = -(v_ego * v_ego - TAIL_V * TAIL_V) / (2.0 * room)
    else:
      a = -v_ego * v_ego / (2.0 * remaining)
  else:
    a = -_tail_a(v_ego) * max(1.0, _tail_dist(v_ego) / remaining)
  return max(min(a, 0.0), _floor(v_ego))


class StopAssist:
  def __init__(self, dt):
    self.dt = dt
    self.failed = False
    self.odo = 0.0
    self.cmd = 0.0
    self.active = False
    self.sign_stop_at = None
    self.hold_t = 0.0
    self.latch_t = 0.0
    self.cooldown_until = -1.0
    self.state = "off"   # for logging: off / light / sign / hold
    self.prev_state = "off"
    self.log_n = 0
    self.stop_x = -1.0

  @staticmethod
  def _lead_before(lead_present, lead_d, dist):
    return bool(lead_present and lead_d < dist + LEAD_CLEARANCE)

  def _full_stop_target(self, v_ego, v, x, lead):
    if v_ego < MIN_SPEED:
      return None
    stopped = np.nonzero(v < STOP_V)[0]
    if stopped.size == 0:
      return None
    stop_x = float(x[stopped[0]])
    self.stop_x = stop_x
    if self._lead_before(*lead, stop_x):
      return None
    target = max(MIN_TARGET_DIST, STOP_FRACTION * stop_x - STOP_MARGIN)
    if -v_ego * v_ego / (2.0 * target) > ENGAGE_DECEL:
      return None
    comfort = min(LIGHT_COMFORT_DECEL, _tail_a(v_ego))
    a_margin = max(_stop_decel(v_ego, target), -comfort)       # aim short of the model, comfortably
    a_bound = _stop_decel(v_ego, stop_x - LIGHT_HARD_GAP)      # but always before the model's own stop point
    a = min(a_margin, a_bound)
    if v_ego <= TAIL_V:
      a = max(a, -_tail_a(v_ego))
    self.state = "light"
    return a

  def _rolling_stop_dist(self, v_ego, v, x, lead, line_m):
    if not SIGN_STOP_ENABLED:
      return None
    if not (ROLL_SPEED[0] < v_ego < ROLL_SPEED[1]) or self.odo < self.cooldown_until:
      return None
    i = int(np.argmin(v))
    if v[i] >= ROLL_V or v[i] < STOP_V:
      return None
    slow_x = float(x[i])
    if not (ROLL_MIN_DIST < slow_x < ROLL_MAX_DIST) or self._lead_before(*lead, slow_x):
      return None
    # stop sign confirmed by Tesla's own stop line near where the model slows
    if line_m is None or line_m >= NO_LINE or abs(line_m - slow_x) > SIGN_LINE_MATCH:
      return None
    dist = max(MIN_TARGET_DIST, SIGN_STOP_FRACTION * slow_x - SIGN_STOP_MARGIN)
    comfortable = max(v_ego * v_ego - TAIL_V * TAIL_V, 0.0) / (2.0 * SIGN_COMFORT_DECEL) + _tail_dist(min(v_ego, TAIL_V))
    return max(dist, min(comfortable, slow_x - SIGN_SLOW_POINT_GAP))

  def _target(self, v_ego, v, x, lead, line_m):
    if self.sign_stop_at is not None:
      remaining = self.sign_stop_at - self.odo
      self.latch_t += self.dt
      overshot = remaining < -OVERSHOOT_RELEASE and v_ego > STANDSTILL_V
      if self._lead_before(*lead, max(remaining, 0.0)) or overshot or self.latch_t > LATCH_TIMEOUT:
        self.sign_stop_at = None
        self.cooldown_until = self.odo + COOLDOWN_DIST
        return None
      if v_ego < STANDSTILL_V:
        self.hold_t += self.dt
        if self.hold_t >= HOLD_TIME:
          self.sign_stop_at = None
          self.cooldown_until = self.odo + COOLDOWN_DIST
          return None
        self.state = "hold"
        return HOLD_ACCEL
      self.hold_t = 0.0
      self.state = "sign"
      return _stop_decel(v_ego, remaining)

    full = self._full_stop_target(v_ego, v, x, lead)
    if full is not None:
      return full

    dist = self._rolling_stop_dist(v_ego, v, x, lead, line_m)
    if dist is not None:
      self.sign_stop_at = self.odo + dist
      self.hold_t = self.latch_t = 0.0
      self.state = "sign"
      return _stop_decel(v_ego, dist)
    return None

  def _log(self, v_ego, line_m):
    # error-level events are kept in the uploaded qlog: state changes, and every 0.5 s while active
    self.log_n += 1
    if self.state != self.prev_state or (self.active and self.log_n >= 10):
      cloudlog.event("banrig_stopassist", error=True, state=self.state, active=self.active, v=round(v_ego, 2),
                     cmd=round(self.cmd, 2), stop_x=round(self.stop_x, 1),
                     sign_rem=round(self.sign_stop_at - self.odo, 1) if self.sign_stop_at is not None else -1.0,
                     line_m=line_m if line_m is not None else -1.0)
      self.log_n = 0
    self.prev_state = self.state

  def update(self, engaged, gas_pressed, v_ego, a_start, plan_v, plan_x, lead_present, lead_d, line_m):
    """Returns (accel, should_stop) while active, else None. a_start: the planner's current accel (smooth start)."""
    self.odo += max(v_ego, 0.0) * self.dt
    self.state = "off"
    self.stop_x = -1.0
    target = None
    if engaged and not gas_pressed and not self.failed:
      try:
        v = np.asarray(plan_v, dtype=np.float64)
        x = np.asarray(plan_x, dtype=np.float64)
        if v.size and v.size == x.size:
          target = self._target(v_ego, v, x, (lead_present, lead_d), line_m)
      except Exception:
        cloudlog.exception("banrig stop_assist: disabled after an error")
        self.failed = True
    if target is None:
      self.sign_stop_at = None if (not engaged or gas_pressed) else self.sign_stop_at

    if target is not None:
      if not self.active:
        self.active, self.cmd = True, a_start
      self.cmd = float(np.clip(target, self.cmd - JERK * self.dt, self.cmd + RELEASE_JERK * self.dt))
    elif self.active:
      if not engaged or gas_pressed:
        self.active = False
      else:
        self.cmd += RELEASE_JERK * self.dt   # let go smoothly
        if self.cmd >= 0.0:
          self.active = False

    self._log(v_ego, line_m)
    if not self.active:
      return None
    self.cmd = max(self.cmd, A_MIN)
    return self.cmd, bool(v_ego < STANDSTILL_V and self.state in ("hold", "light"))
