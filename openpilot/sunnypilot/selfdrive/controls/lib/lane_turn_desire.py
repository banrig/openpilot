"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from openpilot.cereal import custom

from openpilot.common.constants import CV
from openpilot.common.params import Params

TurnDirection = custom.ModelDataV2SP.TurnDirection

LANE_CHANGE_SPEED_MIN = 20 * CV.MPH_TO_MS
# banrig: in a town/village (speed limit <= 50 km/h) a blinker below this speed means a turn, not a lane change
TOWN_TURN_SPEED = 45 * CV.KPH_TO_MS
TOWN_SPEED_LIMIT = 50 * CV.KPH_TO_MS + 0.5


class LaneTurnController:
  def __init__(self, desire_helper):
    self.DH = desire_helper
    self.turn_direction = TurnDirection.none
    self.params = Params()
    self.lane_turn_value = float(self.params.get("LaneTurnValue", return_default=True)) * CV.MPH_TO_MS
    self.param_read_counter = 0
    self.enabled = self.params.get_bool("LaneTurnDesire")
    self.in_town = False
    self.sm = None
    try:
      import openpilot.cereal.messaging as messaging
      self.sm = messaging.SubMaster(["longitudinalPlanSP"])
    except Exception:
      self.sm = None

  def update_town(self) -> None:
    # town = the resolved speed limit (Tesla's, from Speed Limit Assist) is 50 km/h or less
    if self.sm is None:
      return
    try:
      self.sm.update(0)
      limit = self.sm["longitudinalPlanSP"].speedLimit.resolver.speedLimit
      self.in_town = 0.0 < limit <= TOWN_SPEED_LIMIT
    except Exception:
      self.in_town = False

  def turn_speed(self) -> float:
    """Below this speed a single blinker is a turn (when Lane Turn Desire is on)."""
    if not self.enabled:
      return 0.0
    return max(self.lane_turn_value, TOWN_TURN_SPEED) if self.in_town else self.lane_turn_value

  def read_params(self):
    self.enabled = self.params.get_bool("LaneTurnDesire")
    value = float(self.params.get("LaneTurnValue", return_default=True)) * CV.MPH_TO_MS
    self.lane_turn_value = min(float(LANE_CHANGE_SPEED_MIN), value)

  def update_params(self) -> None:
    if self.param_read_counter % 50 == 0:
      self.read_params()
    self.param_read_counter += 1
    self.update_town()

  def update_lane_turn(self, blindspot_left: bool, blindspot_right: bool, left_blinker: bool, right_blinker: bool, v_ego: float) -> None:
    turn_speed = self.turn_speed() if self.enabled else self.lane_turn_value
    if left_blinker and not right_blinker and v_ego < turn_speed and not blindspot_left:
      self.turn_direction = TurnDirection.turnLeft
    elif right_blinker and not left_blinker and v_ego < turn_speed and not blindspot_right:
      self.turn_direction = TurnDirection.turnRight
    else:
      self.turn_direction = TurnDirection.none

  def get_turn_direction(self):
    if not self.enabled:
      return TurnDirection.none
    return self.turn_direction
