#!/usr/bin/env python3
import numpy as np

import openpilot.cereal.messaging as messaging
from opendbc.car.interfaces import ACCEL_MIN, ACCEL_MAX
from openpilot.common.constants import CV
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.controls.lib.accel_boost import AccelBoost
from openpilot.selfdrive.controls.lib.curve_speed import CurveSpeed
from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import LongitudinalMpc, LongitudinalPlanSource
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import T_IDXS as T_IDXS_MPC
from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N, get_accel_from_plan, should_stop
from openpilot.selfdrive.car.cruise import V_CRUISE_MAX, V_CRUISE_UNSET
from openpilot.common.swaglog import cloudlog

from openpilot.sunnypilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlannerSP
from openpilot.sunnypilot.banrig.stopline import StopLinePlanner, read_share
from openpilot.sunnypilot.banrig.stop_assist import StopAssist
from openpilot.sunnypilot.banrig.map_poi import MapPoi

J_CRUISE_VALS = [1.6, 1.2, 0.8, 0.6]
J_CRUISE_BP = [0., 10.0, 25., 40.]
A_CRUISE_MIN = -1.3  # banrig: was -0.5, too weak to slow from 90 to 50 before a village (needs ~1.1 m/s^2 over 200 m)
# banrig: comfortable cruise acceleration, without the e2e cap the cruise law used ACCEL_MAX (2.0 m/s^2)
A_CRUISE_MAX_BP = [0., 10., 20., 30.]
A_CRUISE_MAX_VALS = [1.1, 1.0, 0.75, 0.6]  # banrig: gentler (was 1.5/1.3/1.0/0.8, felt too brisk)
A_FORCE_DECEL_MIN = -1.2  # unresponsive driver, soft disable
CONTROL_N_T_IDX = ModelConstants.T_IDXS[:CONTROL_N]
# banrig: let the model's speed in when its path ahead needs slowing (curve, roundabout, turn, end of road)
E2E_CURVE_LAT_ACC = 1.3  # m/s^2 lateral accel the model path ahead would need at cruise speed (was 2.0: braked too late)
E2E_CURVE_HOLD = 3.0  # s
E2E_CURVE_DECEL_GAIN = 1.35  # stronger model braking before curves / roundabouts
E2E_CURVE_DECEL_MIN = -2.0  # m/s^2


def get_cruise_accel(v_cruise, v_ego, a_cruise_prev, a_target_prev, dt, a_min=A_CRUISE_MIN):
  target_accel = np.clip(v_cruise - v_ego, a_min, min(ACCEL_MAX, float(np.interp(v_ego, A_CRUISE_MAX_BP, A_CRUISE_MAX_VALS))))
  j_cruise = np.interp(v_ego, J_CRUISE_BP, J_CRUISE_VALS)
  target_accel = float(np.clip(target_accel, min(a_cruise_prev, a_target_prev) - j_cruise * dt, a_cruise_prev + j_cruise * dt))

  return target_accel


class LongitudinalPlanner(LongitudinalPlannerSP):
  def __init__(self, CP, CP_SP, init_v=0.0, init_a=0.0, dt=DT_MDL):
    self.CP = CP
    self.mpc = LongitudinalMpc(dt=dt)
    LongitudinalPlannerSP.__init__(self, self.CP, CP_SP, self.mpc)
    self.fcw = False
    self.dt = dt
    self.accel_boost = AccelBoost()
    self.curve_speed = CurveSpeed(dt)

    self.v_desired_filter = FirstOrderFilter(init_v, 2.0, self.dt)
    self.a_cruise = init_a
    self.output_a_target = init_a
    self.output_should_stop = False
    self.e2e_curve_t = 0.0
    self.stop_line = StopLinePlanner(dt)  # banrig: Tesla DAS stop line / traffic light
    self.stop_assist = StopAssist(dt)  # banrig: brake along the model's planned stop (port of eyezenheim's stop-line assist)
    self.map_poi = MapPoi(dt)  # banrig: roundabouts / T-junctions / stop signs ahead from OpenStreetMap + GPS

    self.v_desired_trajectory = np.zeros(CONTROL_N)
    self.a_desired_trajectory = np.zeros(CONTROL_N)
    self.j_desired_trajectory = np.zeros(CONTROL_N)

  def update(self, sm):
    LongitudinalPlannerSP.update(self, sm)

    v_ego = sm['carState'].vEgo
    personality = sm['selfdriveState'].personality
    v_cruise_kph = min(sm['carState'].vCruise, V_CRUISE_MAX)
    v_cruise = v_cruise_kph * CV.KPH_TO_MS
    a_cruise_min = A_CRUISE_MIN
    if sm['controlsState'].forceDecel:
      v_cruise = 0.0
      a_cruise_min = A_FORCE_DECEL_MIN

    long_control_off = sm['controlsState'].longControlState == LongCtrlState.off

    # Reset current state when not engaged, or user is controlling the speed
    reset_state = long_control_off if self.CP.openpilotLongitudinalControl else not sm['selfdriveState'].enabled
    # PCM cruise speed may be updated a few cycles later, check if initialized
    v_cruise_initialized = sm['carState'].vCruise != V_CRUISE_UNSET
    reset_state = reset_state or not v_cruise_initialized

    if reset_state:
      self.v_desired_filter.x = v_ego
      self.output_a_target = np.clip(sm['carState'].aEgo, ACCEL_MIN, ACCEL_MAX)
      self.a_cruise = self.output_a_target
      self.accel_boost.reset()
      self.curve_speed.reset()

    # Prevent divergence, smooth in current v_ego
    self.v_desired_filter.x = max(0.0, self.v_desired_filter.update(v_ego))

    # No change cost when user is controlling the speed, or when standstill
    prev_accel_constraint = not (reset_state or sm['carState'].standstill)

    # Get new v_cruise and a_target from Smart Cruise Control and Speed Limit Assist
    prev_output_a_target = self.output_a_target  # the cruise law's lower bound, before update_targets reseeds it
    v_cruise, self.output_a_target = LongitudinalPlannerSP.update_targets(self, sm, self.v_desired_filter.x, self.output_a_target, v_cruise)

    self.mpc.set_weights(prev_accel_constraint, personality=personality)
    if self.CP.openpilotLongitudinalControl:
      self.mpc.set_cur_state(self.v_desired_filter.x, self.output_a_target)
      self.mpc.update(sm['modelV2'], sm['radarState'], personality=personality)
    else:
      self.mpc.set_cur_state(v_ego, sm['carState'].aEgo)
      self.mpc.update(None, sm['radarState'], personality=personality)

    self.v_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC, self.mpc.v_solution)
    self.a_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC, self.mpc.a_solution)
    self.j_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC[:-1], self.mpc.j_solution)

    # TODO counter is only needed because radar is glitchy, remove once radar is gone
    self.fcw = self.mpc.crash_cnt > 2 and not sm['carState'].standstill
    if self.fcw:
      cloudlog.info("FCW triggered")

    # Save starting point for next iteration
    a_prev = self.output_a_target

    action_t =  self.CP.longitudinalActuatorDelay + DT_MDL
    output_a_target_mpc = get_accel_from_plan(self.v_desired_trajectory, self.a_desired_trajectory, CONTROL_N_T_IDX,
                                              action_t=action_t)
    output_should_stop_mpc = should_stop(v_ego, output_a_target_mpc)
    curve_offset = self.curve_speed.update(sm['modelV2'], sm['vehicleParameters'].roll)
    output_a_target_e2e = sm['modelV2'].action.desiredAcceleration + curve_offset
    # zoompilot: Set Speed Assist shapes the model's accel itself, so the boost only applies with it off.
    # The boost runs every frame so its filters stay current when the driver turns Set Speed Assist off.
    output_a_target_e2e_boosted = self.accel_boost.update(sm, output_a_target_e2e, curve_offset)
    if not self.e2e_set_speed.enabled:
      output_a_target_e2e = output_a_target_e2e_boosted
    output_should_stop_e2e = sm['modelV2'].action.shouldStop
    output_a_target_e2e, output_should_stop_e2e = LongitudinalPlannerSP.update_e2e_target(self, sm, output_a_target_e2e,
                                                                                          output_should_stop_e2e, reset_state)

    self.a_cruise = get_cruise_accel(v_cruise, self.v_desired_filter.x, self.a_cruise, prev_output_a_target, self.dt, a_cruise_min)
    self.a_cruise = LongitudinalPlannerSP.update_cruise_accel(self, self.a_cruise)
    cruise_should_stop = should_stop(v_ego, self.a_cruise)

    candidates = [(output_a_target_mpc, self.mpc.source, output_should_stop_mpc),
                  (self.a_cruise, LongitudinalPlanSource.cruise, cruise_should_stop)]
    # banrig: use the driving model's speed only when it wants to stop (e.g. red light, stop line) or its path
    # ahead needs slowing (curve, roundabout, turn), not as a general speed cap - on unlit rural roads it held
    # ~53 km/h on a straight 90 road despite cruise / speed limit target
    e2e_curve = self._e2e_curve_needed(sm['modelV2'], max(v_ego, v_cruise))
    if output_should_stop_e2e or e2e_curve:
      if e2e_curve and output_a_target_e2e < 0.0:
        output_a_target_e2e = max(output_a_target_e2e * E2E_CURVE_DECEL_GAIN, min(output_a_target_e2e, E2E_CURVE_DECEL_MIN))
      candidates.append((output_a_target_e2e, LongitudinalPlanSource.e2e, output_should_stop_e2e))

    # banrig: stop line / traffic light reported by the Tesla autopilot ECU (CAN 0x25D)
    if self.CP.openpilotLongitudinalControl:
      try:
        sl = self.stop_line.update(read_share(), v_ego, v_cruise, sm['carState'].gasPressed, not reset_state,
                                   self.map_poi.signals_ahead())
      except Exception:
        sl = None
      if sl is not None:
        candidates.append((sl[0], LongitudinalPlanSource.e2e, sl[1]))

      # banrig: earlier, smoother braking along the model's planned stop (red light, stop line, stop sign)
      try:
        md, lead, das = sm['modelV2'], sm['radarState'].leadOne, read_share()
        sa = self.stop_assist.update(not reset_state, sm['carState'].gasPressed, v_ego, a_prev, md.velocity.x, md.position.x,
                                     lead.present, lead.dRel, das[1] if das is not None else None)
      except Exception:
        sa = None
      if sa is not None:
        candidates.append((sa[0], LongitudinalPlanSource.e2e, sa[1]))

      # banrig: roundabout / T-junction / stop sign ahead on our road (OpenStreetMap + GPS)
      try:
        gps_key = 'gpsLocationExternal' if 'gpsLocationExternal' in sm.data else 'gpsLocation'
        lead = sm['radarState'].leadOne
        mp = self.map_poi.update(sm[gps_key], sm.alive[gps_key], v_ego, v_cruise, sm['carState'].gasPressed, not reset_state,
                                 left_blinker=sm['carState'].leftBlinker, right_blinker=sm['carState'].rightBlinker,
                                 lead_d=lead.dRel if lead.status else None)
      except Exception:
        mp = None
      if mp is not None:
        candidates.append((mp[0], LongitudinalPlanSource.cruise, mp[1]))

    output_a_target, self.mpc.source, _ = min(candidates, key=lambda c: c[0])
    self.output_should_stop = any(should_stop for _, _, should_stop in candidates)
    self.output_a_target = np.clip(output_a_target, ACCEL_MIN, ACCEL_MAX)

    self.v_desired_filter.x = self.v_desired_filter.x + self.dt * (self.output_a_target + a_prev) / 2.0

  def _e2e_curve_needed(self, md, v_check):
    yaw = np.abs(np.array(md.orientationRate.z, dtype=float))
    vx = np.array(md.velocity.x, dtype=float)
    if len(yaw) and len(yaw) == len(vx):
      lat_acc = float(np.max(yaw / np.maximum(vx, 1.0))) * v_check ** 2  # at the speed cruise would drive
      if lat_acc > E2E_CURVE_LAT_ACC:
        self.e2e_curve_t = E2E_CURVE_HOLD
    self.e2e_curve_t = max(0.0, self.e2e_curve_t - self.dt)
    return self.e2e_curve_t > 0.0

  def publish(self, sm, pm):
    plan_send = messaging.new_message('longitudinalPlan')

    plan_send.valid = sm.all_checks()

    longitudinalPlan = plan_send.longitudinalPlan
    longitudinalPlan.modelMonoTime = sm.logMonoTime['modelV2']
    longitudinalPlan.processingDelay = (plan_send.logMonoTime - sm.logMonoTime['modelV2']) / 1e9
    longitudinalPlan.solverExecutionTime = self.mpc.solve_time

    longitudinalPlan.speeds = self.v_desired_trajectory.tolist()
    longitudinalPlan.accels = self.a_desired_trajectory.tolist()
    longitudinalPlan.jerks = self.j_desired_trajectory.tolist()

    longitudinalPlan.hasLead = sm['radarState'].leadOne.present or sm['radarState'].leadTwo.present
    longitudinalPlan.longitudinalPlanSource = self.mpc.source
    longitudinalPlan.fcw = self.fcw

    longitudinalPlan.aTarget = float(self.output_a_target)
    longitudinalPlan.shouldStop = bool(self.output_should_stop)
    longitudinalPlan.allowBrake = True

    pm.send('longitudinalPlan', plan_send)

    self.publish_longitudinal_plan_sp(sm, pm)
