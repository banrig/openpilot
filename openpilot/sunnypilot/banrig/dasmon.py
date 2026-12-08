#!/usr/bin/env python3
"""
banrig: Tesla DAS monitor - logs DAS signals and hands the stop line / light to the planner (stopline.py).

Logs changes of the Tesla autopilot ECU's view of traffic lights / stop lines
(CAN 0x25D DAS_road: DAS_trafficLightColor, DAS_stopLineDist) and of its ACC target type
(CAN 0x389 DAS_status2: DAS_ACC_report, DAS_longCollisionWarning) together with GPS and speed.
Written as error-level cloudlog events, so they are kept in the uploaded qlog.
Runs inside card on the CAN batch card already has.
"""
import time

from openpilot.common.swaglog import cloudlog
from openpilot.sunnypilot.banrig.stopline import write_share, SHARE_MIN_DT
from openpilot.sunnypilot.banrig.tap120 import TapDetector

DAS_ROAD = 0x25D      # 605
DAS_STATUS2 = 0x389   # 905
DAS_STATUS = 0x39B    # 923
DAS_CONTROL = 0x2B9   # 697
DAS_BUSES = (0, 2, 128, 130)
COLORS = {0: "NONE", 1: "RED", 2: "GREEN", 3: "YELLOW"}
ACC_REPORT_NAMES = {0: "NONE", 1: "CIPV", 6: "STOP_SIGN", 7: "TRAFFIC_LIGHT", 23: "CAMERA_ONLY"}
# navigation -> autopilot map data (undecoded, logged raw to find out what Tesla sends while navigating)
NAV_IDS = {0x238: "UI_driverAssistMapData", 0x3C8: "UI_driverAssistMapData_S"}   # 568, 968 (vehicle bus 1)
NAV_BUSES = (1, 129)
NAV_MIN_DT = 1.0
UI_STATUS2 = 0x3DF     # 991, vehicle bus: UI_activeTouchPoints in byte 3 (three-finger tap -> tap120)


def decode_das_road(dat: bytes):
  return dat[3] & 0x7, dat[2] * 0.5          # color, stop line distance [m] (127.5 = none)


def decode_das_status(dat: bytes):
  v = int.from_bytes(dat, "little")
  return (v & 0xf, (v >> 4) & 0x3, (v >> 6) & 0x3, (v >> 22) & 0x3, (v >> 32) & 0x3, (v >> 37) & 0x7)


def decode_das_control(dat: bytes):
  v = int.from_bytes(dat, "little")
  return (v >> 16) & 0x3, (v >> 12) & 0xf     # aebEvent, accState


def decode_curve_info(v2: int, v: int):
  """Tesla curve speed info (logging only, to learn if the DAS still computes it while comma drives):
  0x389 DAS_accSpeedLimit 0|10 x0.4 mph (1023 SNA, 0 none) -> km/h, 0x39B DAS_csaState 35|2, DAS_fleetSpeedState 40|2,
  DAS_autopilotHandsOnState 42|4"""
  lim = v2 & 0x3ff
  lim_kph = -1 if lim == 1023 else round(lim * 0.4 * 1.609344)
  return lim_kph, (v >> 35) & 0x3, (v >> 40) & 0x3, (v >> 42) & 0xf


def decode_das_status2(dat: bytes):
  v = int.from_bytes(dat, "little")
  return (v >> 26) & 0x1f, (v >> 48) & 0xf    # ACC_report, longCollisionWarning


class DasMonitor:
  """In-process variant used by card: scans the CAN list card already has (no extra 'can' subscriber,
  a separate subscriber to 'can' caused commIssue). Logging only."""
  def __init__(self):
    self.color, self.stop, self.report, self.lcw = 0, 127.5, 0, 0
    self.status = (0, 0, 0, 0, 0, 0)   # autopilotState, blindSpotL, blindSpotR, FCW, sideCollisionWarning, laneDepartureWarning
    self.ctrl = (0, 0)                 # aebEvent, accState (Tesla DAS original, camera side only)
    self.last_key = None
    self.last_log = 0.
    self.nav_last = {}                 # address -> (payload, monotonic time of last log)
    self.share_last = 0.
    self.road_seen = False
    self.tap = TapDetector()
    self.v2_raw = 0
    self.st_raw = 0
    self.curve_last = None
    self.curve_t = 0.

  def _nav(self, address, dat):
    prev = self.nav_last.get(address)
    now = time.monotonic()
    if prev is not None and (prev[0] == dat or now - prev[1] < NAV_MIN_DT):
      return
    self.nav_last[address] = (bytes(dat), now)
    cloudlog.event("banrig_nav", error=True, msg_id=hex(address), name=NAV_IDS[address], dat=bytes(dat).hex())

  def update(self, can_list):
    for _, frames in can_list:
      for address, dat, src in frames:
        if address == UI_STATUS2 and src in NAV_BUSES and len(dat) > 3:
          self.tap.update(dat[3])
        elif address in NAV_IDS and src in NAV_BUSES:
          self._nav(address, dat)
        elif address == DAS_ROAD and len(dat) == 6 and src in DAS_BUSES:
          self.color, self.stop = decode_das_road(dat)
          self.road_seen = True
        elif address == DAS_STATUS2 and len(dat) == 8 and src in DAS_BUSES:
          self.report, self.lcw = decode_das_status2(dat)
          self.v2_raw = int.from_bytes(dat, "little")
        elif address == DAS_STATUS and len(dat) == 8 and src in DAS_BUSES:
          self.status = decode_das_status(dat)
          self.st_raw = int.from_bytes(dat, "little")
        elif address == DAS_CONTROL and len(dat) == 8 and src == 2:
          self.ctrl = decode_das_control(dat)

    now = time.monotonic()
    if self.road_seen and now - self.share_last >= SHARE_MIN_DT:
      # hand the stop line / light to the longitudinal planner (banrig stopline)
      try:
        write_share(self.color, self.stop)
      except Exception:
        pass
      self.share_last = now

    curve = decode_curve_info(self.v2_raw, self.st_raw) + (self.report,)
    if curve != self.curve_last and now - self.curve_t > 0.5:
      try:
        cloudlog.event("banrig_csa", error=True, acc_speed_limit_kph=curve[0], csa_state=curve[1], fleet_speed_state=curve[2],
                       hands_on_state=curve[3], acc_report=curve[4])
      except Exception:
        pass
      self.curve_last, self.curve_t = curve, now

    stop_bucket = self.stop if self.stop >= 127. else round(self.stop / 5.) * 5
    urgent = (self.status[3], self.status[4], self.ctrl[0], self.lcw)
    key = (self.color, stop_bucket, self.report) + self.status + self.ctrl + (self.lcw,)
    urgent_changed = self.last_key is None or urgent != (self.last_key[6], self.last_key[7], self.last_key[9], self.last_key[11])
    if key != self.last_key and (urgent_changed or now - self.last_log > 0.2):
      ap, bsl, bsr, fcw, scw, ldw = self.status
      cloudlog.event("banrig_das", error=True, light=COLORS.get(self.color, str(self.color)), stop_line_m=self.stop,
                     acc_report=ACC_REPORT_NAMES.get(self.report, str(self.report)), lcw=self.lcw,
                     ap_state=ap, bs_left=bsl, bs_right=bsr, fcw=fcw, side_cw=scw, ldw=ldw,
                     aeb=self.ctrl[0], acc_state=self.ctrl[1])
      self.last_key = key
      self.last_log = now
