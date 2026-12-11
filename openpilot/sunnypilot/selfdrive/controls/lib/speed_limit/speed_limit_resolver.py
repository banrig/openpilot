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
MEM_HOLD = 120.  # m, banrig: hold a remembered village sign this far past its position until the car reads it
# banrig: a 30 km/h zone is cruised at 40 km/h (other limits keep the configured offset)
ZONE30 = 30. * CV.KPH_TO_MS
ZONE30_TARGET = 40. * CV.KPH_TO_MS
ZONE30_TOL = 1.5 * CV.KPH_TO_MS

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

    # banrig: start slowing down ~200 m before a village entry (map limit ahead or a remembered sign)
    self._mem_sign = None
    self._mem_hold = 0.
    self._map_antic = False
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

  def _zone30_offset(self, offset: float) -> float:
    if self.offset_type != OffsetType.off and abs(self.speed_limit - ZONE30) < ZONE30_TOL:
      return max(offset, ZONE30_TARGET - self.speed_limit)
    return offset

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

    # banrig: unixTimestampMillis is wall-clock time, compare with time.time() (monotonic made the distance huge -> never anticipated)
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

    # banrig: anticipate only a village entry (car limit >= 65 km/h down to <= 55 km/h), never lower limits
    # inside a village (e.g. a 30 zone). Start slowing down ANTICIPATE_DIST m before the sign (or earlier if
    # LIMIT_ADAPT_ACC needs more room).
    if self._is_village_entry(next_speed_limit) and next_speed_limit < self.v_ego:
      adapt_time = (next_speed_limit - self.v_ego) / LIMIT_ADAPT_ACC
      adapt_distance = self.v_ego * adapt_time + 0.5 * LIMIT_ADAPT_ACC * adapt_time ** 2

      window = max(adapt_distance, ANTICIPATE_DIST) + (30. if self._map_antic else 0.)  # 30 m hysteresis, no flicker
      if distance_to_speed_limit_ahead <= window:
        self.limit_solutions[SpeedLimitSource.map] = next_speed_limit
        self.distance_solutions[SpeedLimitSource.map] = max(distance_to_speed_limit_ahead, 1.)
        self._map_antic = True
        return
    self._map_antic = False

  def _is_village_entry(self, new_limit: float) -> bool:
    car_limit = self.limit_solutions.get(SpeedLimitSource.car, 0.)
    return car_limit >= 65. / 3.6 and 0. < new_limit <= 55. / 3.6

  def _remembered_signs(self, sm: messaging.SubMaster) -> None:
    """banrig: signs remembered on earlier drives (where the car reported a lower limit). Used for a village
    entry when the map has no lower limit ahead. A remembered sign we drive past without the car confirming
    it is forgotten."""
    if self._sign_mem is None:
      return
    gps = sm[self._gps_location_service]
    gps_ok = SpeedLimitSignMemory.gps_ok(gps)
    car_limit = self.limit_solutions[SpeedLimitSource.car]
    self._sign_mem.learn(car_limit, self.v_ego, gps, gps_ok)

    if self._mem_sign is not None:
      if 0. < car_limit <= self._mem_sign["lim"] + 0.5:
        self._mem_sign = None  # car confirmed the sign
      else:
        self._mem_hold -= self.v_ego * DT_MDL
        if self._mem_hold <= 0.:
          if gps_ok and SpeedLimitSignMemory.passed(self._mem_sign, gps.latitude, gps.longitude, gps.bearingDeg):
            cloudlog.warning(f"banrig sign memory: forget sign {self._mem_sign}")
            self._sign_mem.forget(self._mem_sign)
          self._mem_sign = None

    if not gps_ok:
      return
    map_dist = self.distance_solutions[SpeedLimitSource.map]
    # look as far ahead as braking from v_ego to 50 km/h at LIMIT_ADAPT_ACC needs, at least ANTICIPATE_DIST
    v_village = 50. / 3.6
    look = ANTICIPATE_DIST
    if self.v_ego > v_village:
      t_adapt = (v_village - self.v_ego) / LIMIT_ADAPT_ACC
      look = max(look, self.v_ego * t_adapt + 0.5 * LIMIT_ADAPT_ACC * t_adapt ** 2)
    if self._mem_sign is not None:
      look += 30.  # hysteresis, no flicker at the edge of the look-ahead
    mem_limit, mem_dist, mem_sign = self._sign_mem.lookup(gps.latitude, gps.longitude, gps.bearingDeg, car_limit, self.v_ego,
                                                          max_dist=look)
    if mem_limit > 0. and self._is_village_entry(mem_limit) and mem_limit < self.v_ego and \
       (map_dist <= 0. or mem_dist < map_dist):
      if self._mem_sign is None or self._mem_sign is not mem_sign:
        cloudlog.warning(f"banrig anticipate: limit {mem_limit * 3.6:.0f} km/h in {mem_dist:.0f} m from memory, "
                         f"car {car_limit * 3.6:.0f}")
      self._mem_sign = mem_sign
      self._mem_hold = mem_dist + MEM_HOLD
      self.limit_solutions[SpeedLimitSource.map] = mem_limit
      self.distance_solutions[SpeedLimitSource.map] = max(mem_dist, 1.)
    elif self._mem_sign is not None and self._mem_hold > 0. and map_dist <= 0.:
      # just past the remembered sign: hold its limit until the car reads the sign (up to MEM_HOLD m),
      # so the target does not jump back up for a moment
      self.limit_solutions[SpeedLimitSource.map] = self._mem_sign["lim"]
      self.distance_solutions[SpeedLimitSource.map] = max(self._mem_hold - MEM_HOLD, 1.)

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

  def _resolve_limit_sources(self, sm: messaging.SubMaster) -> tuple[float, float, custom.LongitudinalPlanSP.SpeedLimit.Source]:
    """Get limit solutions from each data source"""
    self._get_from_car_state(sm)
    self._get_from_map_data(sm)
    try:
      self._remembered_signs(sm)
    except Exception:
      cloudlog.exception("banrig sign memory failed")

    source = self._get_source_solution_according_to_policy()
    speed_limit = self.limit_solutions[source] if source else 0.
    distance = self.distance_solutions[source] if source else 0.

    return speed_limit, distance, source

  def update(self, v_ego: float, sm: messaging.SubMaster) -> None:
    self.v_ego = v_ego
    self.update_params()

    self.speed_limit, self.distance, self.source = self._resolve_limit_sources(sm)
    self.speed_limit_offset = self._zone30_offset(self._get_speed_limit_offset())

    self.update_speed_limit_states()

    self.frame += 1
