"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import time

import openpilot.cereal.messaging as messaging
from openpilot.cereal import custom
from openpilot.common.constants import CV
from openpilot.common.gps import get_gps_location_service
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.common.swaglog import cloudlog
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD, get_sanitize_int_param
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit import LIMIT_MAX_MAP_DATA_AGE, LIMIT_ADAPT_ACC
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.limits import COMMIT_FRAC, OP_LONG_COAST_A, get_planning_limits
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.common import Policy, OffsetType
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.source_auto import AutoSource, CarLimitHold, car_shows_limit, is_auto
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.sign_memory import SpeedLimitSignMemory, ANTICIPATE_DIST

SpeedLimitSource = custom.LongitudinalPlanSP.SpeedLimit.Source

ALL_SOURCES = tuple(SpeedLimitSource.schema.enumerants.values())


class SpeedLimitResolver:
  limit_solutions: dict[custom.LongitudinalPlanSP.SpeedLimit.Source, float]
  distance_solutions: dict[custom.LongitudinalPlanSP.SpeedLimit.Source, float]
  v_ego: float
  speed_limit: float
  speed_limit_last: float
  speed_limit_final: float
  speed_limit_final_last: float
  distance: float
  source: custom.LongitudinalPlanSP.SpeedLimit.Source
  speed_limit_offset: float

  def __init__(self, CP=None, CP_SP=None):
    self.params = Params()
    self.frame = -1
    # swap to the upcoming lower limit once we are inside the braking distance the
    # platform can actually deliver (openpilot long coasts to it); the fixed LIMIT_ADAPT_ACC remains the no-CP fallback
    if CP is None:
      self._adapt_acc = LIMIT_ADAPT_ACC
    else:
      a_budget = OP_LONG_COAST_A if CP.openpilotLongitudinalControl else get_planning_limits(CP).a_budget
      self._adapt_acc = -COMMIT_FRAC * a_budget

    self._car_reports = car_shows_limit(CP, CP_SP)
    self._car_hold = CarLimitHold()
    self._auto = AutoSource()

    self._gps_location_service = get_gps_location_service(self.params)
    self.limit_solutions = {}  # Store for speed limit solutions from different sources
    self.distance_solutions = {}  # Store for distance to current speed limit start for different sources

    self.policy = self.params.get("SpeedLimitPolicy", return_default=True)
    self.policy = get_sanitize_int_param(
      "SpeedLimitPolicy",
      Policy.min().value,
      Policy.max().value,
      self.params
    )
    self._policy_to_sources_map = {
      Policy.car_state_only: [SpeedLimitSource.car],
      Policy.map_data_only: [SpeedLimitSource.map],
      Policy.car_state_priority: [SpeedLimitSource.car, SpeedLimitSource.map],
      Policy.map_data_priority: [SpeedLimitSource.map, SpeedLimitSource.car],
      Policy.combined: [SpeedLimitSource.car, SpeedLimitSource.map],
    }
    self.source = SpeedLimitSource.none
    for source in ALL_SOURCES:
      self._reset_limit_sources(source)

    self.is_metric = self.params.get_bool("IsMetric")
    self.offset_type = get_sanitize_int_param(
      "SpeedLimitOffsetType",
      OffsetType.min().value,
      OffsetType.max().value,
      self.params
    )
    self.offset_value = self.params.get("SpeedLimitValueOffset", return_default=True)

    self.speed_limit = 0.
    self.speed_limit_last = 0.
    self.speed_limit_final = 0.
    self.speed_limit_final_last = 0.
    self.speed_limit_offset = 0.

    # banrig: anticipate lower map limit ahead even with car_state_priority (brake ~200 m before the sign)
    self._antic_limit = 0.
    self._antic_remaining = 0.
    self._antic_sign = None
    try:
      self._sign_mem = SpeedLimitSignMemory()
      cloudlog.warning(f"banrig sign memory: {len(self._sign_mem.signs)} signs, {self._sign_mem.path}")
    except Exception:
      cloudlog.exception("banrig sign memory init failed")
      self._sign_mem = None

  def update_speed_limit_states(self) -> None:
    self.speed_limit_final = self.speed_limit + self.speed_limit_offset

    if self.speed_limit > 0.:
      self.speed_limit_last = self.speed_limit
      self.speed_limit_final_last = self.speed_limit_final

  @property
  def speed_limit_valid(self) -> bool:
    return self.speed_limit > 0.

  @property
  def speed_limit_last_valid(self) -> bool:
    return self.speed_limit_last > 0.

  def update_params(self):
    if self.frame % int(PARAMS_UPDATE_PERIOD / DT_MDL) == 0:
      self.policy = self.params.get("SpeedLimitPolicy", return_default=True)
      self.is_metric = self.params.get_bool("IsMetric")
      self.offset_type = self.params.get("SpeedLimitOffsetType", return_default=True)
      self.offset_value = self.params.get("SpeedLimitValueOffset", return_default=True)

  def _get_speed_limit_offset(self) -> float:
    if self.offset_type == OffsetType.off:
      return 0
    elif self.offset_type == OffsetType.fixed:
      return float(self.offset_value * (CV.KPH_TO_MS if self.is_metric else CV.MPH_TO_MS))
    elif self.offset_type == OffsetType.percentage:
      return float(self.offset_value * 0.01 * self.speed_limit)
    else:
      raise NotImplementedError("Offset not supported")

  def _reset_limit_sources(self, source: custom.LongitudinalPlanSP.SpeedLimit.Source) -> None:
    self.limit_solutions[source] = 0.
    self.distance_solutions[source] = 0.

  def _get_from_car_state(self, sm: messaging.SubMaster) -> None:
    self._reset_limit_sources(SpeedLimitSource.car)
    self.limit_solutions[SpeedLimitSource.car] = self._car_hold.update(sm['carStateSP'].speedLimit)
    self.distance_solutions[SpeedLimitSource.car] = 0.

  def _get_from_map_data(self, sm: messaging.SubMaster) -> None:
    self._reset_limit_sources(SpeedLimitSource.map)
    self._process_map_data(sm)

  def _process_map_data(self, sm: messaging.SubMaster) -> None:
    gps_data = sm[self._gps_location_service]
    map_data = sm['liveMapDataSP']

    # banrig: unixTimestampMillis is wall-clock time, compare with time.time() (monotonic made distance huge -> never anticipated)
    gps_fix_age = time.time() - gps_data.unixTimestampMillis * 1e-3
    if gps_fix_age > LIMIT_MAX_MAP_DATA_AGE:
      return

    speed_limit = map_data.speedLimit if map_data.speedLimitValid else 0.
    next_speed_limit = map_data.speedLimitAhead if map_data.speedLimitAheadValid else 0.

    self._calculate_map_data_limits(sm, speed_limit, next_speed_limit)

  def _calculate_map_data_limits(self, sm: messaging.SubMaster, speed_limit: float, next_speed_limit: float) -> None:
    gps_data = sm[self._gps_location_service]
    map_data = sm['liveMapDataSP']

    distance_since_fix = self.v_ego * min(max(time.time() - gps_data.unixTimestampMillis * 1e-3, 0.), 2.)
    distance_to_speed_limit_ahead = max(0., map_data.speedLimitAheadDistance - distance_since_fix)

    self.limit_solutions[SpeedLimitSource.map] = speed_limit
    self.distance_solutions[SpeedLimitSource.map] = 0.

    # FIXME-SP: this is not working as expected
    if 0. < next_speed_limit < self.v_ego:
      adapt_time = (next_speed_limit - self.v_ego) / self._adapt_acc
      adapt_distance = self.v_ego * adapt_time + 0.5 * self._adapt_acc * adapt_time ** 2

      if distance_to_speed_limit_ahead <= max(adapt_distance, ANTICIPATE_DIST):
        self.limit_solutions[SpeedLimitSource.map] = next_speed_limit
        self.distance_solutions[SpeedLimitSource.map] = distance_to_speed_limit_ahead

  def _get_source_solution_according_to_policy(self) -> custom.LongitudinalPlanSP.SpeedLimit.Source:
    # Auto (source_auto.py) takes every policy but car-only and map-only, so below runs only for those two
    if is_auto(self.policy, self._car_reports):
      return self._auto.pick(self.limit_solutions[SpeedLimitSource.car], self.limit_solutions[SpeedLimitSource.map],
                             self.distance_solutions[SpeedLimitSource.map], self.v_ego)

    sources_for_policy = self._policy_to_sources_map[Policy(self.policy)]

    if Policy(self.policy) != Policy.combined:
      # They are ordered in the order of preference, so we pick the first that's non-zero
      for source in sources_for_policy:
        if self.limit_solutions[source] > 0.:
          return source
      return SpeedLimitSource.none

    sources_with_limits = [(s, limit) for s, limit in [(s, self.limit_solutions[s]) for s in sources_for_policy] if limit > 0.]
    if sources_with_limits:
      return min(sources_with_limits, key=lambda x: x[1])[0]

    return SpeedLimitSource.none

  def _anticipate_map_limit(self, source, speed_limit: float, distance: float, sm: messaging.SubMaster):
    """banrig: with car_state_priority, start slowing down ANTICIPATE_DIST m before a lower limit ahead,
    taken from the map or from signs remembered on earlier drives (learned where the car reported a lower limit).
    Hold the anticipated limit up to ANTIC_HOLD m past the expected sign until the car reports it."""
    ANTIC_HOLD = 120.  # m
    car_limit = self.limit_solutions[SpeedLimitSource.car]
    gps = sm[self._gps_location_service]
    gps_ok = SpeedLimitSignMemory.gps_ok(gps)

    if self._sign_mem is not None:
      self._sign_mem.learn(car_limit, self.v_ego, gps, gps_ok)

    if Policy(self.policy) != Policy.car_state_priority or source != SpeedLimitSource.car:
      self._antic_limit, self._antic_remaining, self._antic_sign = 0., 0., None
      return speed_limit, distance, source

    map_limit = self.limit_solutions[SpeedLimitSource.map]
    map_dist = self.distance_solutions[SpeedLimitSource.map]

    cand_limit, cand_dist, cand_sign = 0., 0., None
    if map_dist > 0. and 0. < map_limit < car_limit - 1.:
      cand_limit, cand_dist = map_limit, map_dist
    if self._sign_mem is not None and gps_ok:
      mem_limit, mem_dist, mem_sign = self._sign_mem.lookup(gps.latitude, gps.longitude, gps.bearingDeg, car_limit, self.v_ego)
      if mem_limit > 0. and (cand_limit <= 0. or mem_dist < cand_dist):
        cand_limit, cand_dist, cand_sign = mem_limit, mem_dist, mem_sign

    # banrig: anticipate only a village entry (car limit >= 65 km/h down to <= 55 km/h),
    # never lower limits inside a village (e.g. a 30 zone)
    if not (car_limit >= 65. / 3.6 and 0. < cand_limit <= 55. / 3.6):
      cand_limit, cand_dist, cand_sign = 0., 0., None

    if cand_limit > 0.:
      if abs(cand_limit - self._antic_limit) > 0.1:
        cloudlog.warning(f"banrig anticipate: limit {cand_limit * 3.6:.0f} km/h in {cand_dist:.0f} m, "
                         f"from {'memory' if cand_sign is not None else 'map'}, car {car_limit * 3.6:.0f}")
      self._antic_limit = cand_limit
      self._antic_remaining = cand_dist + ANTIC_HOLD
      self._antic_sign = cand_sign
    else:
      self._antic_remaining = max(0., self._antic_remaining - self.v_ego * DT_MDL)

    # car confirmed the lower limit: done
    if self._antic_limit > 0. and car_limit <= self._antic_limit + 0.5:
      self._antic_limit, self._antic_remaining, self._antic_sign = 0., 0., None
      return speed_limit, distance, source

    # hold used up without confirmation: forget a remembered sign we clearly drove past
    if self._antic_limit <= 0. or self._antic_remaining <= 0.:
      if self._antic_sign is not None and self._sign_mem is not None and gps_ok and \
         SpeedLimitSignMemory.passed(self._antic_sign, gps.latitude, gps.longitude, gps.bearingDeg):
        self._sign_mem.forget(self._antic_sign)
      self._antic_limit, self._antic_remaining, self._antic_sign = 0., 0., None
      return speed_limit, distance, source

    return self._antic_limit, max(0., self._antic_remaining - ANTIC_HOLD), SpeedLimitSource.map

  def _resolve_limit_sources(self, sm: messaging.SubMaster) -> tuple[float, float, custom.LongitudinalPlanSP.SpeedLimit.Source]:
    """Get limit solutions from each data source"""
    self._get_from_car_state(sm)
    self._get_from_map_data(sm)

    source = self._get_source_solution_according_to_policy()
    speed_limit = self.limit_solutions[source] if source else 0.
    distance = self.distance_solutions[source] if source else 0.

    try:
      speed_limit, distance, source = self._anticipate_map_limit(source, speed_limit, distance, sm)
    except Exception:
      cloudlog.exception("banrig anticipate failed")
      self._antic_limit, self._antic_remaining, self._antic_sign = 0., 0., None

    return speed_limit, distance, source

  def update(self, v_ego: float, sm: messaging.SubMaster) -> None:
    self.v_ego = v_ego
    self.update_params()

    self.speed_limit, self.distance, self.source = self._resolve_limit_sources(sm)
    self.speed_limit_offset = self._get_speed_limit_offset()

    self.update_speed_limit_states()

    self.frame += 1
