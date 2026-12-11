"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import numpy as np

from openpilot.common.swaglog import cloudlog
from openpilot.common.transformations.camera import DEVICE_CAMERAS

MAX_CAMERA_OFFSET = 0.35  # m, the settings' range


# The offset in use is filtered towards its setting on every calibration message, so a setting changed on the
# road moves the model's view over a few seconds. A filter never arrives: left to itself it changed the transform
# four times a second for 33 s after every start (a setting of 0.08 m, until float32 stopped moving), and jetlink's
# early warp takes a frame the old way on every change of transform. So it starts at the setting, and within
# SETTLED of it, it is the setting: 1 mm is a third of a pixel at the horizon.
SETTLED = 1e-3

# banrig: outside villages on roads with a centre line but no right edge line, the model keeps to the verge (right
# wheels on the edge, Tesla's lane-departure chime). Centre line sure and right line not seen for NO_EDGE_ON s at
# speed: move the model's centre NO_EDGE_SHIFT m to the left; the right line back for NO_EDGE_OFF s, or slow
# (villages), takes it away. The filter in update() blends it in over a few seconds. Positive = left.
NO_EDGE_SHIFT = 0.15     # m
NO_EDGE_ON = 2.0         # s
NO_EDGE_OFF = 1.5        # s
NO_EDGE_CENTRE = 0.8     # centre (left) line probability
NO_EDGE_RIGHT_ON = 0.4   # right line probability below this: not seen
NO_EDGE_RIGHT_OFF = 0.6  # right line probability above this: seen again
NO_EDGE_V_ON = 45. / 3.6   # m/s, outside villages
NO_EDGE_V_OFF = 35. / 3.6  # m/s


class CameraOffsetHelper:
  def __init__(self):
    self.camera_offset = 0.0
    self.actual_camera_offset = 0.0
    self._started = False
    self.edge_shift = 0.0
    self._no_edge_t = 0.
    self._edge_t = 0.

  @staticmethod
  def get_v_horizon(intrinsics, rpy_calib):
    cy = intrinsics[1, 2]
    if len(rpy_calib) == 3 and np.isfinite(rpy_calib).all():
      fy = intrinsics[1, 1]
      pitch = rpy_calib[1]
      return float(cy - fy * np.tan(pitch))
    return float(cy)

  @staticmethod
  def apply_camera_offset(model_transform, height, offset_param, v_horizon):
    shear = np.eye(3, dtype=np.float32)
    shear[0, 1] = offset_param / height
    shear[0, 2] = -offset_param / height * v_horizon
    model_transform = (shear @ model_transform).astype(np.float32)
    return model_transform

  def set_offset(self, offset):
    self.camera_offset = offset
    if not self._started:
      # the first setting of a start: nothing has been seen through another to move away from
      self._started = True
      self.actual_camera_offset = offset

  def load_offset(self, params):
    offset = params.get("CameraOffset", return_default=True)
    if offset is None or not np.isfinite(offset) or abs(offset) > MAX_CAMERA_OFFSET + 1e-6:  # older sunnypilot stored whole centimeters
      offset = 0.0
      params.put("CameraOffset", offset)
    self.set_offset(offset)

  def update_no_edge(self, lane_line_probs, v_ego: float, dt: float) -> None:
    """Fed with every model output (laneLineProbs: left-left, left, right, right-right)."""
    if len(lane_line_probs) < 3:
      return
    centre, right = float(lane_line_probs[1]), float(lane_line_probs[2])
    if self.edge_shift == 0.:
      no_edge = centre > NO_EDGE_CENTRE and right < NO_EDGE_RIGHT_ON and v_ego > NO_EDGE_V_ON
      self._no_edge_t = self._no_edge_t + dt if no_edge else 0.
      if self._no_edge_t >= NO_EDGE_ON:
        self.edge_shift, self._edge_t = NO_EDGE_SHIFT, 0.
        cloudlog.warning(f"banrig no-edge shift on: centre {centre:.2f} right {right:.2f} v {v_ego * 3.6:.0f}")
    else:
      if v_ego < NO_EDGE_V_OFF:
        self._edge_t = NO_EDGE_OFF
      else:
        self._edge_t = self._edge_t + dt if right > NO_EDGE_RIGHT_OFF else 0.
      if self._edge_t >= NO_EDGE_OFF:
        self.edge_shift, self._no_edge_t = 0., 0.
        cloudlog.warning(f"banrig no-edge shift off: right {right:.2f} v {v_ego * 3.6:.0f}")

  def update(self, model_transform_main, model_transform_extra, sm, main_wide_camera, extra_wide_camera=True):
    target = self.camera_offset + self.edge_shift
    self.actual_camera_offset = (0.9 * self.actual_camera_offset) + (0.1 * target)
    if abs(self.actual_camera_offset - target) < SETTLED:
      self.actual_camera_offset = target
    dc = DEVICE_CAMERAS[(str(sm['deviceState'].deviceType), str(sm['narrowRoadCameraState'].sensor))]
    height = sm["extrinsicsCalibration"].height[0] if sm['extrinsicsCalibration'].height else 1.22
    rpy_calib = sm['extrinsicsCalibration'].rpyCalib

    intrinsics_main = dc.wide_road.intrinsics if main_wide_camera else dc.narrow_road.intrinsics
    v_horizon_main = self.get_v_horizon(intrinsics_main, rpy_calib)
    model_transform_main = self.apply_camera_offset(model_transform_main, height, self.actual_camera_offset, v_horizon_main)

    intrinsics_extra = dc.wide_road.intrinsics if extra_wide_camera else dc.narrow_road.intrinsics
    v_horizon_extra = self.get_v_horizon(intrinsics_extra, rpy_calib)
    model_transform_extra = self.apply_camera_offset(model_transform_extra, height, self.actual_camera_offset, v_horizon_extra)
    return model_transform_main, model_transform_extra
