"""
Build banrig map points (roundabout entries, T-junction road ends, stop signs) from an OSM .pbf.
Output: npz with "trail" points leading to each target: lat, lon, brg (travel direction, deg), dist (m to target), kind, tid.
ang_r/ang_l (per target id): sharpest turn to the right / left in deg (T-junctions and side roads)
res_*: points every 20 m along residential (kind 1) / living streets (kind 2) in RESIDENTIAL_REGION, with
  bearing and oneway (1 forward, -1 backward, 0 both)
sig_lat/sig_lon: traffic signals (also signal-controlled crossings)
kind: 1 roundabout entry, 2 T-junction (our road ends, only left/right), 3 stop sign,
      4/5/6 side road to the right / left / both (only used with the blinker on; trail EXIT_TRAIL_LEN)
      9 curve of a main road (radius < CURVE_MAX_R), target speed sqrt(CURVE_A_LAT * r) in tspd (km/h)
      8 sharp bend of the road itself (>= BEND_MIN deg within +-BEND_PROBE m, no junction), angle in ang_r / ang_l
      7 roundabout exit, seen from the ring (right blinker; trail RING_TRAIL_LEN along the ring)
usage: python3 make_poi.py in.osm.pbf out.npz
"""
import math, sys
import numpy as np
import osmium

DRIVE = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street", "road",
         "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link"}
TRAIL_LEN = 450.
EXIT_TRAIL_LEN = 260.
EXIT_STEP = 30.
EXIT_SKIP_FROM = {"residential", "living_street", "road"}   # slow streets: the stock turn desire (< 32 km/h) is enough ...
RESIDENTIAL_REGION = (47.72, 16.95, 48.88, 18.25)            # ... except around Trnava region (home area): all streets
EXIT_MIN_TURN, EXIT_MAX_TURN = 35., 165.
RING_TRAIL_LEN = 60.
BEND_TRAIL_LEN = 200.
RING_STEP = 8.
STEP = 20.
BRG_PROBE = 25.
ANG_PROBE_FAR = 45.
BEND_PROBE = 20.
CURVE_PROBE = 25.
CURVE_PROBE2 = 40.
CURVE_MAX_R = 220.
CURVE_A_LAT = 2.3      # m/s^2: comfortable (2.0 was slower than the driver in most curves)
CURVE_MAX_V = 75.      # km/h: faster curves are left to the model (and data size)
CURVE_SKIP = {"residential", "living_street", "road"}
CURVE_TRAIL_LEN = 320.
CURVE_REGION = (47.70, 16.80, 48.95, 18.90)   # west Slovakia (Bratislava, Trnava, Nitra regions): data size
BEND_MIN = 60.
RES_STEP = 20.
T_MIN_TURN = 55.
R = 6371000.


def dist(a, b):
  dn = math.radians(b[0] - a[0]) * R
  de = math.radians(b[1] - a[1]) * R * math.cos(math.radians(a[0]))
  return math.hypot(dn, de)


def brg(a, b):
  dn = math.radians(b[0] - a[0])
  de = math.radians(b[1] - a[1]) * math.cos(math.radians(a[0]))
  return math.degrees(math.atan2(de, dn)) % 360.


def adiff(a, b):
  return (a - b + 180.) % 360. - 180.


class H(osmium.SimpleHandler):
  def __init__(self):
    super().__init__()
    self.ways = []      # (nodes, coords, oneway, rb, hw)
    self.stops = {}     # node id -> direction tag
    self.signals = []   # (lat, lon) of highway=traffic_signals
    self.loc = {}

  def node(self, n):
    hw = n.tags.get("highway")
    if hw == "traffic_signals" or n.tags.get("crossing") == "traffic_signals":
      self.signals.append((n.location.lat, n.location.lon))
    if hw == "stop":
      self.stops[n.id] = n.tags.get("direction", "")

  def way(self, w):
    hw = w.tags.get("highway")
    if hw not in DRIVE:
      return
    try:
      nodes = [n.ref for n in w.nodes]
      coords = [(n.lat, n.lon) for n in w.nodes]
    except osmium.InvalidLocationError:
      return
    if len(nodes) < 2:
      return
    rb = w.tags.get("junction") in ("roundabout", "circular")
    ow = w.tags.get("oneway", "")
    oneway = 1 if (ow in ("yes", "true", "1") or rb or hw == "motorway") else (-1 if ow == "-1" else 0)
    self.ways.append((nodes, coords, oneway, rb, hw))


def main(src, dst):
  h = H()
  h.apply_file(src, locations=True, idx="flex_mem")
  print("ways", len(h.ways), "stops", len(h.stops), "signals", len(h.signals), flush=True)
  ways = h.ways
  loc = {}
  inc = {}   # node -> list of (way idx, pos)
  for wi, (nodes, coords, _, _, _) in enumerate(ways):
    for p, (n, c) in enumerate(zip(nodes, coords)):
      loc[n] = c
      inc.setdefault(n, []).append((wi, p))

  def edges(n):
    """edges leaving node n: (wi, pos, step) where step +1/-1 along the way"""
    out = []
    for wi, p in inc.get(n, ()):
      L = len(ways[wi][0])
      if p + 1 < L:
        out.append((wi, p, 1))
      if p > 0:
        out.append((wi, p, -1))
    return out

  def can_go(wi, step):
    ow = ways[wi][2]
    return ow == 0 or ow == step

  def probe(wi, p, step, d=BRG_PROBE):
    """coordinate ~d m from node (wi,p) along step (stays within the way)"""
    nodes, coords = ways[wi][0], ways[wi][1]
    a = coords[p]
    q = p
    acc = 0.
    while 0 <= q + step < len(nodes):
      acc += dist(coords[q], coords[q + step])
      q += step
      if acc >= d:
        break
    return coords[q]

  def edge_brg(n, wi, p, step):
    return brg(loc[n], probe(wi, p, step))

  def trail(n, wi, p, step, max_len=TRAIL_LEN, sample=STEP, ring=False):
    """walk back from target node n along edge (wi,p,step) (step = direction away from n). returns points."""
    pts = []
    d_tot = 0.
    nxt_sample = 0.
    seen = set()
    cur_w, cur_p, cur_s = wi, p, step
    prev = loc[n]
    pts.append((prev[0], prev[1], (edge_brg(n, wi, p, step) + 180.) % 360., 0.))
    nxt_sample = sample
    while d_tot < max_len:
      nodes, coords = ways[cur_w][0], ways[cur_w][1]
      q = cur_p + cur_s
      if not (0 <= q < len(nodes)):
        break
      c = coords[q]
      seg = dist(prev, c)
      while seg > 0 and d_tot + seg >= nxt_sample and nxt_sample <= max_len:
        f = (nxt_sample - d_tot) / seg
        pt = (prev[0] + (c[0] - prev[0]) * f, prev[1] + (c[1] - prev[1]) * f)
        pts.append((pt[0], pt[1], brg(c, prev), nxt_sample))
        nxt_sample += sample
      d_tot += seg
      prev = c
      cur_p = q
      node = nodes[q]
      if node in seen:
        break
      seen.add(node)
      if q == 0 or q == len(nodes) - 1 or len(inc.get(node, ())) > 1:
        # node joins other ways: continue on the straightest edge we could have come from
        here_dir = brg(c, coords[q - cur_s]) if 0 <= q - cur_s < len(nodes) else None
        best = None
        for ew, ep, es in edges(node):
          if ew == cur_w and es == -cur_s and ep == q:
            continue
          if ways[ew][3] != ring:      # stay off the ring (approach trails) / on it (ring exit trails)
            continue
          if not can_go(ew, -es):      # we travel towards node along -es
            continue
          b = edge_brg(node, ew, ep, es)
          if here_dir is None:
            continue
          turn = abs(adiff((b + 180.) % 360., here_dir))
          if best is None or turn < best[0]:
            best = (turn, ew, ep, es)
        # count real alternatives: stop extending at junctions (another approach could merge)
        if best is None or best[0] > 40.:
          break
        cur_w, cur_p, cur_s = best[1], best[2], best[3]
    return pts

  targets = []   # (kind, node, wi, p, step_away)
  tang = {}      # target index -> (sharpest right turn, sharpest left turn) in deg, 0 = none
  # roundabout entries + T-ends
  # curves of main roads: radius from 3 points +-CURVE_PROBE m along the way, local minima under CURVE_MAX_R
  tspd = {}      # target index -> target speed km/h (curves)
  def along(coords, cum, s_):
    s_ = min(max(s_, 0.), cum[-1])
    j = max(1, int(np.searchsorted(cum, s_)))
    j = min(j, len(cum) - 1)
    f = (s_ - cum[j - 1]) / max(cum[j] - cum[j - 1], 1e-6)
    a, b = coords[j - 1], coords[j]
    return (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)
  ncurve = 0
  for wi, (nodes, coords, oneway, rb, hw) in enumerate(ways):
    if rb or hw in CURVE_SKIP or len(nodes) < 3:
      continue
    cum = [0.]
    for a, b in zip(coords[:-1], coords[1:]):
      cum.append(cum[-1] + dist(a, b))
    if cum[-1] < 2 * CURVE_PROBE:
      continue
    radii = []
    for p in range(len(nodes)):
      if cum[p] < CURVE_PROBE or cum[-1] - cum[p] < CURVE_PROBE:
        radii.append(1e9)
        continue
      rr = []
      for pr in (CURVE_PROBE, CURVE_PROBE2):    # the gentler of the two: a kink between sparse OSM nodes is no curve
        A, B, C = along(coords, cum, cum[p] - pr), coords[p], along(coords, cum, cum[p] + pr)
        a_, b_, c_ = dist(B, C), dist(A, C), dist(A, B)
        s2 = (a_ + b_ + c_) / 2.
        area = math.sqrt(max(s2 * (s2 - a_) * (s2 - b_) * (s2 - c_), 0.))
        rr.append(a_ * b_ * c_ / (4. * area) if area > 1e-3 else 1e9)
      radii.append(max(rr))
    for p, r in enumerate(radii):
      if r >= CURVE_MAX_R:
        continue
      if any(radii[q] < r for q in range(len(nodes)) if q != p and abs(cum[q] - cum[p]) < CURVE_PROBE * 1.6):
        continue
      la_, lo_ = coords[p]
      if not (CURVE_REGION[0] <= la_ <= CURVE_REGION[2] and CURVE_REGION[1] <= lo_ <= CURVE_REGION[3]):
        continue
      v_kmh = math.sqrt(CURVE_A_LAT * r) * 3.6
      if v_kmh >= CURVE_MAX_V:
        continue
      for s_ in (1, -1):        # arriving from the -s_ side, travelling along +s_ ... the approach edge is s = -s_
        if not (0 <= p - s_ < len(nodes)) or not can_go(wi, s_):
          continue
        targets.append((9, nodes[p], wi, p, -s_))
        tspd[len(targets) - 1] = v_kmh
        ncurve += 1
  print("curves", ncurve, flush=True)

  # sharp bends of a road itself (no junction, 2 edges): angle over +-BEND_PROBE m, keep the local maxima
  bend_ang = {}
  for n, lst in inc.items():
    es = edges(n)
    if len(es) != 2 or any(ways[wi][3] for wi, _ in lst):
      continue
    (w1, p1, s1), (w2, p2, s2) = es
    t = adiff(brg(loc[n], probe(w2, p2, s2, BEND_PROBE)), (brg(loc[n], probe(w1, p1, s1, BEND_PROBE)) + 180.) % 360.)
    bend_ang[n] = t      # travelling in along edge 1, out along edge 2 (the other way round: -t)
  for n, t in bend_ang.items():
    if abs(t) < BEND_MIN:
      continue
    nbrs = []
    for wi, p in inc[n]:
      nodes = ways[wi][0]
      for q in (p - 1, p + 1):
        if 0 <= q < len(nodes) and nodes[q] in bend_ang and dist(loc[n], loc[nodes[q]]) < BEND_PROBE:
          nbrs.append(abs(bend_ang[nodes[q]]))
    if nbrs and max(nbrs) > abs(t):
      continue
    (w1, p1, s1), (w2, p2, s2) = edges(n)
    for (wi, p, s), tt in (((w1, p1, s1), t), ((w2, p2, s2), -t)):
      if can_go(wi, -s):
        targets.append((8, n, wi, p, s))
        tang[len(targets) - 1] = (tt, 0.) if tt > 0 else (0., -tt)

  for n, lst in inc.items():
    es = edges(n)
    if len(es) < 3:
      continue
    on_rb = any(ways[wi][3] for wi, _ in lst)
    for wi, p, s in es:
      if ways[wi][3]:
        # on the ring, arriving at n: an exit leaves here (kind 7, right blinker on the ring)
        if can_go(wi, -s) and any(not ways[ow_][3] and can_go(ow_, os_) for ow_, op, os_ in es):
          targets.append((7, n, wi, p, s))
        continue
      if not can_go(wi, -s):       # approach along this edge towards n must be allowed
        continue
      if on_rb:
        targets.append((1, n, wi, p, s))
        continue
      a_in = (edge_brg(n, wi, p, s) + 180.) % 360.   # travel direction arriving at n
      outs = []
      outs_ang = []   # how sharp the turn really is: the side road may start shallow and bend (Sered, route 22)
      for ow_, op, os_ in es:
        if ow_ == wi and os_ == s and op == p:
          continue
        if not can_go(ow_, os_):
          continue
        t25 = adiff(edge_brg(n, ow_, op, os_), a_in)
        t_far = adiff(brg(loc[n], probe(ow_, op, os_, ANG_PROBE_FAR)), a_in)
        outs.append(t25)
        outs_ang.append(t_far if (t_far * t25 > 0 and abs(t_far) > abs(t25)) else t25)
      if not outs:
        continue
      rights = [a for t, a in zip(outs, outs_ang) if EXIT_MIN_TURN <= t <= EXIT_MAX_TURN]
      lefts = [-a for t, a in zip(outs, outs_ang) if -EXIT_MAX_TURN <= t <= -EXIT_MIN_TURN]
      angs = (max(rights) if rights else 0., max(lefts) if lefts else 0.)   # sharpest turn on each side
      if min(abs(t) for t in outs) >= T_MIN_TURN:
        targets.append((2, n, wi, p, s))
        tang[len(targets) - 1] = angs
      right = any(EXIT_MIN_TURN <= t <= EXIT_MAX_TURN for t in outs)
      left = any(-EXIT_MAX_TURN <= t <= -EXIT_MIN_TURN for t in outs)
      la_, lo_ = loc[n]
      in_region = RESIDENTIAL_REGION[0] <= la_ <= RESIDENTIAL_REGION[2] and RESIDENTIAL_REGION[1] <= lo_ <= RESIDENTIAL_REGION[3]
      if (right or left) and (ways[wi][4] not in EXIT_SKIP_FROM or in_region):
        targets.append((6 if (right and left) else (4 if right else 5), n, wi, p, s))
        tang[len(targets) - 1] = angs
  # stop signs
  nst = 0
  for n, direc in h.stops.items():
    for wi, p in inc.get(n, ()):
      nodes = ways[wi][0]
      if direc in ("forward", "backward"):
        cands = [1 if direc == "forward" else -1]
      else:
        # travel towards the nearest junction node (degree >= 3) along the way
        best = None
        for s in (1, -1):
          q, d = p, 0.
          while 0 <= q + s < len(nodes) and d < 80.:
            d += dist(ways[wi][1][q], ways[wi][1][q + s])
            q += s
            if len(edges(nodes[q])) >= 3:
              if best is None or d < best[0]:
                best = (d, s)
              break
        if best is None:
          continue
        cands = [best[1]]
      for s in cands:
        if not can_go(wi, s):
          continue
        if not (0 <= p - s < len(nodes)):
          continue
        targets.append((3, n, wi, p, -s))
        nst += 1
  print("bends", sum(t[0] == 8 for t in targets), "ring exits", sum(t[0] == 7 for t in targets), "exits", sum(4 <= t[0] <= 6 for t in targets), "targets", len(targets), "rb", sum(t[0] == 1 for t in targets), "T", sum(t[0] == 2 for t in targets), "stop", nst, flush=True)

  # residential streets / living streets in the region: points along them (speed cap while driving there)
  res = []
  for nodes, coords, oneway, rb, hw in ways:
    if hw not in ("residential", "living_street"):
      continue
    if not any(RESIDENTIAL_REGION[0] <= c[0] <= RESIDENTIAL_REGION[2] and RESIDENTIAL_REGION[1] <= c[1] <= RESIDENTIAL_REGION[3]
               for c in coords[::max(1, len(coords) // 4)]):
      continue
    acc, nxt = 0., 0.
    for a, b in zip(coords[:-1], coords[1:]):
      seg = dist(a, b)
      bb = brg(a, b)
      while seg > 0 and acc + seg >= nxt:
        f = (nxt - acc) / seg
        res.append((a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, bb, 1 if hw == "residential" else 2, oneway))
        nxt += RES_STEP
      acc += seg
  res = np.array(res, dtype=np.float64) if res else np.zeros((0, 5))
  print("residential points", len(res), flush=True)

  rows = []
  for tid, (k, n, wi, p, s) in enumerate(targets):
    if k == 7:
      tr = trail(n, wi, p, s, RING_TRAIL_LEN, RING_STEP, ring=True)
    elif k == 8:
      tr = trail(n, wi, p, s, BEND_TRAIL_LEN, EXIT_STEP)
    elif k == 9:
      tr = trail(n, wi, p, s, CURVE_TRAIL_LEN, EXIT_STEP)
    elif k >= 4:
      tr = trail(n, wi, p, s, EXIT_TRAIL_LEN, EXIT_STEP)
    else:
      tr = trail(n, wi, p, s)
    for la, lo, b, d in tr:
      rows.append((la, lo, b, d, k, tid))
  a = np.array(rows, dtype=np.float64)
  print("points", len(a), flush=True)
  np.savez_compressed(dst, lat=a[:, 0].astype(np.float32), lon=a[:, 1].astype(np.float32), brg=a[:, 2].astype(np.int16),
                      dist=a[:, 3].astype(np.uint16), kind=a[:, 4].astype(np.uint8), tid=a[:, 5].astype(np.int32),
                      sig_lat=np.array([x[0] for x in h.signals], np.float32), sig_lon=np.array([x[1] for x in h.signals], np.float32),
                      res_lat=res[:, 0].astype(np.float32), res_lon=res[:, 1].astype(np.float32), res_brg=res[:, 2].astype(np.int16),
                      res_kind=res[:, 3].astype(np.uint8), res_ow=res[:, 4].astype(np.int8),
                      tspd=np.array([tspd.get(i, 0) for i in range(len(targets))], np.uint8),
                      ang_r=np.array([tang.get(i, (0, 0))[0] for i in range(len(targets))], np.uint8),
                      ang_l=np.array([tang.get(i, (0, 0))[1] for i in range(len(targets))], np.uint8),
                      tlat=np.array([loc[t[1]][0] for t in targets], np.float64), tlon=np.array([loc[t[1]][1] for t in targets], np.float64))


if __name__ == "__main__":
  main(sys.argv[1], sys.argv[2])
