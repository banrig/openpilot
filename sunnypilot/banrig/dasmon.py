#!/usr/bin/env python3
"""
banrig: Tesla DAS monitor - logging only, controls nothing.

Logs changes of the Tesla autopilot ECU's view of traffic lights / stop lines
(CAN 0x25D DAS_road: DAS_trafficLightColor, DAS_stopLineDist) and of its ACC target type
(CAN 0x389 DAS_status2: DAS_ACC_report, DAS_longCollisionWarning) together with GPS and speed.
Written as error-level cloudlog events, so they are kept in the uploaded qlog.
Low CPU: reads only the latest CAN batch 20x per second at low priority.
"""
import os
import time

import cereal.messaging as messaging
from openpilot.common.gps import get_gps_location_service
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog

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


def decode_das_road(dat: bytes):
  return dat[3] & 0x7, dat[2] * 0.5          # color, stop line distance [m] (127.5 = none)


def decode_das_status(dat: bytes):
  v = int.from_bytes(dat, "little")
  return (v & 0xf, (v >> 4) & 0x3, (v >> 6) & 0x3, (v >> 22) & 0x3, (v >> 32) & 0x3, (v >> 37) & 0x7)


def decode_das_control(dat: bytes):
  v = int.from_bytes(dat, "little")
  return (v >> 16) & 0x3, (v >> 12) & 0xf     # aebEvent, accState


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
        if address in NAV_IDS and src in NAV_BUSES:
          self._nav(address, dat)
        elif address == DAS_ROAD and len(dat) == 6 and src in DAS_BUSES:
          self.color, self.stop = decode_das_road(dat)
        elif address == DAS_STATUS2 and len(dat) == 8 and src in DAS_BUSES:
          self.report, self.lcw = decode_das_status2(dat)
        elif address == DAS_STATUS and len(dat) == 8 and src in DAS_BUSES:
          self.status = decode_das_status(dat)
        elif address == DAS_CONTROL and len(dat) == 8 and src == 2:
          self.ctrl = decode_das_control(dat)

    stop_bucket = self.stop if self.stop >= 127. else round(self.stop / 5.) * 5
    urgent = (self.status[3], self.status[4], self.ctrl[0], self.lcw)
    key = (self.color, stop_bucket, self.report) + self.status + self.ctrl + (self.lcw,)
    now = time.monotonic()
    urgent_changed = self.last_key is None or urgent != (self.last_key[6], self.last_key[7], self.last_key[9], self.last_key[11])
    if key != self.last_key and (urgent_changed or now - self.last_log > 0.2):
      ap, bsl, bsr, fcw, scw, ldw = self.status
      cloudlog.event("banrig_das", error=True, light=COLORS.get(self.color, str(self.color)), stop_line_m=self.stop,
                     acc_report=ACC_REPORT_NAMES.get(self.report, str(self.report)), lcw=self.lcw,
                     ap_state=ap, bs_left=bsl, bs_right=bsr, fcw=fcw, side_cw=scw, ldw=ldw,
                     aeb=self.ctrl[0], acc_state=self.ctrl[1])
      self.last_key = key
      self.last_log = now

def _run():
  try:
    os.nice(15)
  except Exception:
    pass

  gps_svc = get_gps_location_service(Params())
  can_sock = messaging.sub_sock("can", conflate=True, timeout=100)
  sm = messaging.SubMaster([gps_svc, "carState"])

  color, stop, report, lcw = 0, 127.5, 0, 0
  last_key = None
  last_log = 0.
  cloudlog.event("banrig_das_start", error=True)

  while True:
    msg = messaging.recv_one_or_none(can_sock)
    sm.update(0)
    if msg is not None:
      for c in msg.can:
        if c.src not in DAS_BUSES:
          continue
        if c.address == DAS_ROAD and len(c.dat) == 6:
          color, stop = decode_das_road(c.dat)
        elif c.address == DAS_STATUS2 and len(c.dat) == 8:
          report, lcw = decode_das_status2(c.dat)

    stop_bucket = stop if stop >= 127. else round(stop / 5.) * 5
    key = (color, stop_bucket, report, lcw)
    now = time.monotonic()
    if key != last_key and now - last_log > 0.2:
      gps = sm[gps_svc]
      cloudlog.event("banrig_das", error=True,
                     light=COLORS.get(color, str(color)), stop_line_m=stop,
                     acc_report=ACC_REPORT_NAMES.get(report, str(report)), lcw=lcw,
                     v_kph=round(sm["carState"].vEgo * 3.6, 1),
                     lat=round(gps.latitude, 6), lon=round(gps.longitude, 6), brg=round(gps.bearingDeg),
                     gps_ok=bool(gps.hasFix))
      last_key = key
      last_log = now

    time.sleep(0.05)


def main():
  # never exit: a dead process would show as 'process not running' and block engagement
  while True:
    try:
      _run()
    except Exception:
      cloudlog.exception("banrig_dasmon failed, restarting")
      time.sleep(5.)


if __name__ == "__main__":
  main()
