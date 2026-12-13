#!/usr/bin/env python3
"""Stop sign detector and stop: with LIVE it stops the car ~1 m before the intersection edge and holds until gas.

What it does, about once a second while onroad (twice a second once a sign was seen):
  - takes the narrow road camera frame (right-hand part of the picture, where Slovak STOP signs stand),
  - runs YOLOX-Nano (COCO class 11 = stop sign) on the comma's CPU at low priority,
  - estimates the distance to the sign from the height of its box (sign height SIGN_H, camera focal length),
  - writes one line per detection to the qlog (errorLogMessage, so it reaches connect with the qlogs),
  - when the car then comes to a standstill within STOP_WINDOW metres, writes where it stopped relative to the sign
    (odometry from carState.vEgo), e.g. "stopped 2.4 m before the sign" or "4.1 m past the sign".

Nothing here is read by the planner or controls. If anything fails (no onnxruntime, no camera, an exception) it logs
once and goes idle, so openpilot is never affected. Log lines start with "stopsign_shadow:".
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from openpilot.common.swaglog import cloudlog

MODEL_PATH = Path(__file__).parent / "yolox_nano.onnx"  # Megvii YOLOX-Nano (Apache-2.0), COCO classes
EXTRA_LIB = "/data/stopsign_pylib"  # onnxruntime is installed here (survives AGNOS updates)
INPUT = 416
STOP_CLASS = 11  # COCO "stop sign"
MIN_SCORE = 0.35
SIGN_H = 0.70  # m: STOP sign height assumed for the distance estimate (Slovak standard sizes are 0.6-0.9 m)
STOP_WINDOW = 60.0  # m: a standstill this soon after the last sign counts as stopping for it
PERIOD_IDLE = 1.0  # s between checks
PERIOD_SIGN = 0.5  # s between checks while a sign is near
MIN_V = 1.0  # m/s: no checks while standing still
# crop of the frame (fractions of width/height): the right-hand two thirds, the middle band
CROP_X = (0.40, 1.00)
CROP_Y = (0.20, 0.78)
# shadow stop plan (logged only)
CAM_TO_BUMPER = 2.0  # m from the windshield camera to the front bumper (Model Y, approx.)
MARGIN = 2.0  # m: the bumper should stop this far before the target (Tesla's stop line, else the sign)
GO_UNTIL_V = 4.0  # m/s: after the release, stop overriding the model's stop once moving this fast
GO_UNTIL_M = 12.0  # m: ... or once this far past the stop
GO_UNTIL_S = 10.0  # s: ... or after this long
CONFIRM_N = 2  # sightings with score >= CONFIRM_SCORE within SIGHT_WINDOW s confirm a sign
CONFIRM_SCORE = 0.5
SIGHT_WINDOW = 3.0
MAX_V = 55 / 3.6  # m/s: faster than this we never plan a stop (signs of side roads)
MAX_DECEL = 2.5  # m/s^2: a stop needing more is not made (would_brake=false)
LIVE = True  # really stop (through plannerd, see planner_hook.py); False = only log
TESLA_DAS_ROAD = 605  # DAS_road on bus 2: byte 2 = distance to Tesla's stop line in METRES (the dbc says 0.5 m,
                      # but on this car it falls 1 unit per metre driven); >= 250 means none / far
EDGE_MAX_PAST_SIGN = 12.0  # m: Tesla's line is trusted up to this far past the sign (seen: 0-11 m, drivers stop there)
EDGE_MIN_BEFORE_SIGN = 2.0  # m: ...and at most this far before it
TESLA_TRUST_DIST = 30.0  # m: Tesla's line wanders further out (-7..+16 m), so only nearer values are used


def log(kind: str, **kw) -> None:
  # errorLogMessage is kept in the qlog (decimation 1), so these lines reach comma connect without full logs
  cloudlog.error("stopsign_shadow: " + json.dumps({"kind": kind, **kw}, separators=(",", ":")))


def load_onnxruntime():
  if EXTRA_LIB not in sys.path:
    sys.path.append(EXTRA_LIB)  # appended: the system numpy etc. stay first
  try:
    import onnxruntime as ort
    return ort
  except ImportError:
    pass
  log("install", status="onnxruntime missing, installing to " + EXTRA_LIB)
  cmds = [[sys.executable, "-m", "pip", "install", "--quiet", "--target", EXTRA_LIB, "onnxruntime"],
          ["uv", "pip", "install", "--quiet", "--python", sys.executable, "--target", EXTRA_LIB, "onnxruntime"]]
  for cmd in cmds:
    try:
      r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
      if r.returncode == 0:
        break
      log("install", status="failed", cmd=cmd[0:3], err=r.stderr[-300:])
    except Exception as e:
      log("install", status="failed", cmd=cmd[0:3], err=str(e)[-300:])
  try:
    import importlib
    importlib.invalidate_caches()
    import onnxruntime as ort
    log("install", status="ok", version=ort.__version__)
    return ort
  except ImportError as e:
    log("install", status="unavailable", err=str(e)[-300:])
    return None


def _grids(size: int):
  g, s = [], []
  for st in (8, 16, 32):
    n = size // st
    yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    g.append(np.stack((xv, yv), 2).reshape(-1, 2))
    s.append(np.full((n * n, 1), st))
  return np.concatenate(g).astype(np.float32), np.concatenate(s).astype(np.float32)


class Detector:
  def __init__(self, ort):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    self.sess = ort.InferenceSession(str(MODEL_PATH), opts, providers=["CPUExecutionProvider"])
    self.inp = self.sess.get_inputs()[0].name
    self.grid, self.stride = _grids(INPUT)

  def detect(self, rgb: np.ndarray):
    """rgb (h, w, 3) uint8 with h, w <= INPUT -> (score, cx, cy, w, h) of the best stop sign in rgb pixels, or None."""
    h, w = rgb.shape[:2]
    img = np.full((INPUT, INPUT, 3), 114, np.uint8)
    img[:h, :w] = rgb
    x = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)[None]).astype(np.float32)  # BGR, as YOLOX expects
    p = self.sess.run(None, {self.inp: x})[0][0]
    score = p[:, 4] * p[:, 5 + STOP_CLASS]
    i = int(score.argmax())
    if score[i] < MIN_SCORE:
      return None
    cx, cy = (p[i, :2] + self.grid[i]) * self.stride[i]
    bw, bh = np.exp(p[i, 2:4]) * self.stride[i]
    return float(score[i]), float(cx), float(cy), float(bw), float(bh)


def crop_rgb(buf):
  """NV12 VisionBuf -> RGB of the crop, downscaled by an integer step to fit INPUT; also returns (x0, y0, step)."""
  W, H, stride, uvo = buf.width, buf.height, buf.stride, buf.uv_offset
  data = np.frombuffer(buf.data, dtype=np.uint8)
  x0, x1 = int(W * CROP_X[0]) & ~1, int(W * CROP_X[1]) & ~1
  y0, y1 = int(H * CROP_Y[0]) & ~1, int(H * CROP_Y[1]) & ~1
  step = 2
  while (x1 - x0) / step > INPUT or (y1 - y0) / step > INPUT:
    step += 2
  y = data[:H * stride].reshape(H, stride)[y0:y1:step, x0:x1:step].astype(np.float32)
  uv = data[uvo:uvo + (H // 2) * stride].reshape(H // 2, stride)
  hs = step // 2
  u = uv[y0 // 2:y1 // 2:hs, x0:x1:step].astype(np.float32)  # interleaved U,V: even columns U
  v = uv[y0 // 2:y1 // 2:hs, x0 + 1:x1 + 1:step].astype(np.float32)
  n_h, n_w = min(y.shape[0], u.shape[0]), min(y.shape[1], u.shape[1], v.shape[1])
  y, u, v = (y[:n_h, :n_w] - 16.0) * 1.164, u[:n_h, :n_w] - 128.0, v[:n_h, :n_w] - 128.0
  rgb = np.stack((y + 1.596 * v, y - 0.392 * u - 0.813 * v, y + 2.017 * u), -1)
  return np.clip(rgb, 0, 255).astype(np.uint8), (x0, y0, step)


class TeslaStopLine:
  """Latest DAS_stopLineDist seen on the party buses (0, 2); None if not sent or 0."""
  def __init__(self):
    self.val, self.t = None, 0.0

  def update(self, sock, decode: bool) -> None:
    from openpilot.cereal import log as capnp_log
    msgs = []
    while True:
      dat = sock.receive(non_blocking=True)
      if dat is None:
        break
      msgs.append(dat)
    if not decode or not msgs:
      return
    for dat in msgs[-20:]:
      with capnp_log.Event.from_bytes(dat) as evt:
        for c in evt.can:
          if c.address == TESLA_DAS_ROAD and c.src == 2 and len(c.dat) == 6:
            raw = c.dat[2]
            self.val, self.t = (float(raw) if raw < 250 else None), time.monotonic()

  def current(self):
    if self.val is None or time.monotonic() - self.t > 1.0:
      return None
    return round(self.val, 1)


def focal_length(W: int) -> float:
  try:
    from openpilot.common.transformations.camera import DEVICE_CAMERAS
    for cfg in DEVICE_CAMERAS.values():
      if cfg.narrow_road.width == W:
        return float(cfg.narrow_road.focal_length)
  except Exception:
    pass
  return 1141.5 if W == 1344 else 2648.0 * W / 1928.0


def _main() -> None:
  try:
    os.nice(19)  # below everything openpilot runs
  except OSError:
    pass
  ort = load_onnxruntime()
  if ort is None:
    while True:
      time.sleep(60)  # stay idle; the manager would otherwise restart us in a loop

  import openpilot.cereal.messaging as messaging
  from msgq.visionipc import VisionIpcClient
  from openpilot.cereal.visionipc import VisionStreamType

  det = Detector(ort)
  sm = messaging.SubMaster(["carState", "selfdriveState", "longitudinalPlan", "carControl"])
  pm = messaging.PubMaster(["customReservedRawData0"])
  can_sock = messaging.sub_sock("can", timeout=0)
  tesla = TeslaStopLine()
  client = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_NARROW_ROAD, True)
  while not client.connect(False):
    time.sleep(0.2)
  f = None
  log("start", model=MODEL_PATH.name, sign_h=SIGN_H, crop_x=CROP_X, crop_y=CROP_Y, version=3, live=LIVE)

  odo, last_t = 0.0, time.monotonic()
  last_sign = None  # (odo at detection, estimated distance m, wall time)
  sightings = []  # recent (wall time, odo, dist, score) of one sign
  plan = None  # {"target_odo", "src", "live", "hold"}: the stop for the current sign
  go = None  # {"odo", "t"}: set when the driver releases a hold with the gas
  done_until = -1.0  # odo: no new plan before this (the sign we just stopped for / skipped)
  stopped = False
  next_check = 0.0
  n_checks, busy = 0, 0.0
  last_pub = 0.0
  while True:
    sm.update(0)
    now = time.monotonic()
    cs = sm["carState"]
    v = max(cs.vEgo, 0.0)
    odo += v * (now - last_t)
    last_t = now
    long_active = bool(sm["carControl"].longActive)
    # Tesla's own stop line distance (DAS_road): only decoded while a sign is near, otherwise the socket is just drained
    tesla.update(can_sock, decode=last_sign is not None or plan is not None)
    lp = sm["longitudinalPlan"]
    model_slowing = lp.aTarget < -0.2 or (len(lp.speeds) and min(lp.speeds) < v - 1.5)

    # ---- live stop: keep it, hold it, or let it go ----
    if plan is not None and plan["live"]:
      if cs.gasPressed:
        log("release" if plan["hold"] else "cancel", why="gas", v_kph=round(v * 3.6, 1), dist_m=round(plan["target_odo"] - odo, 1))
        if plan["hold"]:
          go = {"odo": odo, "t": now}  # the driver said go: keep the model from stopping again at this junction
        plan["live"] = False
        done_until = plan["target_odo"] + 20.0
      elif not long_active:
        log("cancel", why="not_engaged", v_kph=round(v * 3.6, 1), dist_m=round(plan["target_odo"] - odo, 1))
        plan["live"] = False
        done_until = plan["target_odo"] + 20.0
      elif not plan["hold"] and v < 0.1 and plan["target_odo"] - odo < 6.0:
        plan["hold"] = True
        log("hold", vs_plan_m=round(plan["target_odo"] - odo, 1))
    # ---- after the release: "go" until the car is moving and across the junction ----
    if go is not None:
      if not sm["selfdriveState"].enabled or cs.brakePressed or v > GO_UNTIL_V or odo - go["odo"] > GO_UNTIL_M or now - go["t"] > GO_UNTIL_S:
        log("go_end", v_kph=round(v * 3.6, 1), moved_m=round(odo - go["odo"], 1), s=round(now - go["t"], 1), long_active=long_active)
        go = None
      elif now - last_pub > 0.05:
        msg = messaging.new_message(None, valid=True)
        msg.customReservedRawData0 = json.dumps({"go": True}).encode()
        pm.send("customReservedRawData0", msg)
        last_pub = now
    if plan is not None and plan["live"] and now - last_pub > 0.05:
      msg = messaging.new_message(None, valid=True)  # a Data field: set it, do not init() it
      msg.customReservedRawData0 = json.dumps({"dist": round(plan["target_odo"] - odo, 2), "hold": plan["hold"]}).encode()
      pm.send("customReservedRawData0", msg)
      last_pub = now

    # standstill after a sign: where did we stop relative to it?
    if v < 0.1 and not stopped:
      stopped = True
      if last_sign is not None and odo - last_sign[0] < STOP_WINDOW:
        rem = last_sign[1] - (odo - last_sign[0])  # >0: camera stopped before the sign
        extra = {}
        if plan is not None:
          extra = {"plan_src": plan["src"], "vs_plan_m": round(plan["target_odo"] - odo, 1), "live": plan["live"]}
        log("stop", before_sign_m=round(rem, 1), bumper_before_sign_m=round(rem - CAM_TO_BUMPER, 1),
            tesla_line_m=tesla.current(), engaged=bool(sm["selfdriveState"].enabled),
            long_active=long_active, since_seen_s=round(time.time() - last_sign[2], 1), **extra)  # noqa: TID251
        last_sign = None
        sightings = []
        if plan is not None and not plan["live"]:
          done_until = max(done_until, plan["target_odo"] + 20.0)
          plan = None
    elif v > 0.5:
      stopped = False
    if last_sign is not None and odo - last_sign[0] > STOP_WINDOW and (plan is None or not plan["live"]):
      last_sign, plan, sightings = None, None, []
    if plan is not None and not plan["hold"] and odo > plan["target_odo"] + 5:
      log("passed", plan_src=plan["src"], v_kph=round(v * 3.6, 1), live=plan["live"])  # drove on without stopping
      done_until = plan["target_odo"] + 20.0
      plan = None
    if plan is not None and not plan["live"] and odo > done_until:
      plan = None

    period = PERIOD_SIGN if (last_sign is not None or model_slowing) else PERIOD_IDLE
    if v < MIN_V or now < next_check:
      time.sleep(0.02)
      continue
    buf = client.recv(timeout_ms=100)
    if buf is None:
      continue
    if f is None:
      f = focal_length(buf.width)
    t0 = time.monotonic()
    rgb, (x0, y0, step) = crop_rgb(buf)
    hit = det.detect(rgb)
    busy += time.monotonic() - t0
    n_checks += 1
    next_check = now + (PERIOD_SIGN if hit else period)
    if hit:
      score, cx, cy, bw, bh = hit
      h_px = bh * step  # box height in full-resolution pixels
      dist = f * SIGN_H / max(h_px, 1.0)
      last_sign = (odo, dist, time.time())  # noqa: TID251
      sightings = [x for x in sightings if time.time() - x[0] < SIGHT_WINDOW] + [(time.time(), odo, dist, score)]  # noqa: TID251
      log("sign", score=round(score, 2), dist_m=round(dist, 1), box_h_px=round(h_px, 1),
          x_px=round(x0 + cx * step), y_px=round(y0 + cy * step), v_kph=round(v * 3.6, 1),
          engaged=bool(sm["selfdriveState"].enabled), model_slowing=bool(model_slowing), tesla_line_m=tesla.current())

      # plan the stop. Positions are along the road in camera odometry (odo).
      sure = [x for x in sightings if x[3] >= CONFIRM_SCORE]
      if len(sure) >= CONFIRM_N and odo > done_until and (plan is None or not plan["hold"]):
        p_sign = float(np.median([x[1] + x[2] for x in sure]))  # where the sign stands
        tl = tesla.current()
        if tl is not None and tl <= TESLA_TRUST_DIST:
          p_line = odo + CAM_TO_BUMPER + tl  # Tesla measures from the front bumper
          p_edge = min(max(p_line, p_sign - EDGE_MIN_BEFORE_SIGN), p_sign + EDGE_MAX_PAST_SIGN)
          src = "tesla" if abs(p_edge - p_line) < 0.01 else "tesla_clamped"
        else:
          p_line, p_edge, src = None, p_sign, ("sign" if tl is None else "sign_tesla_far")
        target = p_edge - MARGIN - CAM_TO_BUMPER  # camera odometry when the bumper is MARGIN before the edge
        dist_left = target - odo
        a_req = v * v / (2.0 * max(dist_left, 0.1))
        first = plan is None
        if first:
          ok = v < MAX_V and model_slowing and a_req <= MAX_DECEL and long_active
          plan = {"target_odo": target, "src": src, "live": bool(LIVE and ok), "hold": False}
          if not ok:
            done_until = target + 20.0  # skipped: no live stop for this sign
        elif plan["live"] and (target >= plan["target_odo"] or v * v / (2.0 * max(target - odo, 0.1)) <= MAX_DECEL):
          plan["target_odo"], plan["src"] = target, src  # further on: always; nearer: only while it stays gentle
        if first or n_checks % 2 == 0:
          log("plan", src=src, live=plan["live"], bumper_dist_m=round(dist_left, 1), a_req=round(a_req, 2), v_kph=round(v * 3.6, 1),
              would_brake=bool(a_req <= MAX_DECEL), model_slowing=bool(model_slowing), long_active=long_active,
              sign_ahead_m=round(p_sign - odo - CAM_TO_BUMPER, 1), tesla_line_m=tl, edge_past_sign_m=round(p_edge - p_sign, 1),
              tesla_past_sign_m=(round(p_line - p_sign, 1) if p_line is not None else None), n=len(sure), first=first)
    if n_checks % 300 == 0:
      log("load", checks=n_checks, avg_ms=round(1000 * busy / n_checks))


def main() -> None:
  # The manager watches this process: if it exits, openpilot shows "process not running" and disengages.
  # So it never exits: any error is logged once and the detector goes idle for the rest of the drive.
  try:
    _main()
  except Exception:
    cloudlog.exception("stopsign_shadow: crashed, going idle")
  while True:
    time.sleep(60)


if __name__ == "__main__":
  main()
