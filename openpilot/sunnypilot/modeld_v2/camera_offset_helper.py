"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import numpy as np

from openpilot.common.transformations.camera import DEVICE_CAMERAS
from openpilot.sunnypilot.banrig.map_poi import read_res

MAX_CAMERA_OFFSET = 0.35  # m, the settings' range

# banrig: narrow two-way streets without a centre line (residential, from the map): the model takes the whole road as
# its lane and drives in the middle, cutting the corners at turns. Keep RES_KEEP_RIGHT m to the right there (a negative
# offset moves the model's centre to the right); the filter below blends it in over ~2 s.
RES_KEEP_RIGHT = -0.40    # m


# The offset in use is filtered towards its setting on every calibration message, so a setting changed on the
# road moves the model's view over a few seconds. A filter never arrives: left to itself it changed the transform
# four times a second for 33 s after every start (a setting of 0.08 m, until float32 stopped moving), and jetlink's
# early warp takes a frame the old way on every change of transform. So it starts at the setting, and within
# SETTLED of it, it is the setting: 1 mm is a third of a pixel at the horizon.
SETTLED = 1e-3


class CameraOffsetHelper:
  def __init__(self):
    self.camera_offset = 0.0
    self.actual_camera_offset = 0.0
    self._started = False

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

  def update(self, model_transform_main, model_transform_extra, sm, main_wide_camera, extra_wide_camera=True):
    target = self.camera_offset + (RES_KEEP_RIGHT if read_res() else 0.)
    k = 0.25 if abs(target - self.actual_camera_offset) > 0.1 else 0.1   # runs at 4 Hz: ~2 s for the street shift
    self.actual_camera_offset = ((1. - k) * self.actual_camera_offset) + (k * target)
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
