import json
import math
from collections import defaultdict
from typing import NamedTuple

import fitz

TAU = 2 * math.pi

SEG_LENGTH_BUCKET_PT = 1.0
VOTE_GRID_CELL_PT = 2.0
ROTATION_CLUSTER_TOL_RAD = 0.10
COLOR_CHANNEL_STEPS = 12.0
MAX_VOTER_SEGS = 24
MAX_TOTAL_VOTES = 50000
MIN_VOTER_SEGS = 6
SAGITTA_BUCKET_PT = 1.0
POSE_QUORUM_FRACTION = 0.25
DOT_SAMPLE_SPACING_PT = 0.5
DOT_MATCH_RADIUS_PT = 1.25
TANGENT_PENALTY_PT_PER_RAD = 2.0
COARSE_RECALL_TARGET = 0.92
MIN_MATCHED_DOT_FRACTION = 0.60
MIN_MATCHED_FIT_QUALITY = 0.85
MIN_NOVEL_INK_FRACTION = 0.5
COARSE_DOT_STRIDE = 5
COARSE_RECALL_SLACK = 0.15
INK_GRID_CELL_PT = 2.0
GLUE_PT = 0.02
POINT_EPS_PT = (
    0.06  # below half the 0.12pt lattice quantum: a collapsed zero-size curve
)
LATTICE_MAX_PT = 0.15
LATTICE_MIN_PT = 0.004
LATTICE_STEP_PT = 0.0005
LATTICE_CHANCE_FRACTION = 0.05
HATCH_MIN_LINES = 5
FILL_ROLES = {
    "hatch"
}  # only hatch is excluded from structural chains; declared fill stays
REFINE_MAX_ITERS = 3
FIT_SCALE_MIN = 0.75
FIT_SCALE_MAX = 1.3
FIT_SCALE_STEP_CAP = 0.1
VERIFY_MIDPOINT_TOL_PT = 0.6
VERIFY_LENGTH_TOL_PT = 0.3
VERIFY_ANGLE_TOL_RAD = math.radians(3.0)
VERIFY_GRID_CELL_PT = 2.0
STAMP_MIN_POPULATION = 5


class Seg(NamedTuple):
    kind: str
    mid_x: float
    mid_y: float
    angle: float
    length: float
    color: tuple
    c1_along: float = 0.0
    c1_perp: float = 0.0
    c2_along: float = 0.0
    c2_perp: float = 0.0


class VoteKey(NamedTuple):
    kind: str
    length_q: int
    color: tuple
    sagitta_q: int


class Voter(NamedTuple):
    key: VoteKey
    angle: float
    ux: float
    uy: float


def _sagitta(c1_perp, c2_perp):
    return 3 * (c1_perp + c2_perp) / 8


def qcol(c):
    if c is None:
        return None
    return tuple(round(x * COLOR_CHANNEL_STEPS) for x in c)


def _seg(kind, p1, p2, color, ctrl=(0.0, 0.0, 0.0, 0.0)):
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return None
    return Seg(
        kind, (x1 + x2) / 2, (y1 + y2) / 2, math.atan2(dy, dx), length, color, *ctrl
    )


def _control_offsets(p0, c1, c2, p3):
    dx, dy = p3[0] - p0[0], p3[1] - p0[1]
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return (0.0, 0.0, 0.0, 0.0)
    ux, uy = dx / length, dy / length
    nx, ny = -uy, ux

    def local(p):
        vx, vy = p[0] - p0[0], p[1] - p0[1]
        return (vx * ux + vy * uy, vx * nx + vy * ny)

    c1a, c1p = local(c1)
    c2a, c2p = local(c2)
    return (c1a, c1p, c2a, c2p)


def extract_segments(page):
    mat = page.rotation_matrix

    def T(p):
        q = p * mat
        return (q.x, q.y)

    segs = []
    for path in page.get_drawings():
        color = (qcol(path["color"]), qcol(path["fill"]))
        for it in path["items"]:
            op = it[0]
            if op == "l":
                s = _seg("l", T(it[1]), T(it[2]), color)
                if s:
                    segs.append(s)
            elif op == "c":
                p0, c1, c2, p3 = T(it[1]), T(it[2]), T(it[3]), T(it[4])
                s = _seg("c", p0, p3, color, _control_offsets(p0, c1, c2, p3))
                if s:
                    segs.append(s)
            elif op == "re":
                r = it[1]
                pts = [
                    T(fitz.Point(r.x0, r.y0)),
                    T(fitz.Point(r.x1, r.y0)),
                    T(fitz.Point(r.x1, r.y1)),
                    T(fitz.Point(r.x0, r.y1)),
                ]
                for i in range(4):
                    s = _seg("l", pts[i], pts[(i + 1) % 4], color)
                    if s:
                        segs.append(s)
            elif op == "qu":
                q = it[1]
                pts = [T(q.ul), T(q.ur), T(q.lr), T(q.ll)]
                for i in range(4):
                    s = _seg("l", pts[i], pts[(i + 1) % 4], color)
                    if s:
                        segs.append(s)
    return segs


def segments_in_box_split(segs, box):
    x0, y0, x1, y1 = box
    inside, edge = [], []
    for s in segs:
        hx = math.cos(s.angle) * s.length / 2
        hy = math.sin(s.angle) * s.length / 2
        a_in = x0 <= s.mid_x - hx <= x1 and y0 <= s.mid_y - hy <= y1
        b_in = x0 <= s.mid_x + hx <= x1 and y0 <= s.mid_y + hy <= y1
        if a_in and b_in:
            inside.append(s)
        elif a_in or b_in or (x0 <= s.mid_x <= x1 and y0 <= s.mid_y <= y1):
            edge.append(s)
    return inside, edge


def segments_in_box(segs, box):
    return segments_in_box_split(segs, box)[0]


def _retup(color):
    return tuple(None if c is None else tuple(c) for c in color)


def serialize(segs):
    return json.dumps(segs).encode()


def deserialize(data):
    raw = json.loads(data)
    return [
        Seg(k, mx, my, a, L, _retup(c), c1a, c1p, c2a, c2p)
        for k, mx, my, a, L, c, c1a, c1p, c2a, c2p in raw
    ]


def lattice_fit(segs):
    vals = []
    for s in segs:
        if s.kind != "l":
            continue
        for v in (abs(s.length * math.cos(s.angle)), abs(s.length * math.sin(s.angle))):
            if v > 0.02:
                vals.append(v)
    if len(vals) < 6:
        return None
    g = LATTICE_MAX_PT
    while g >= LATTICE_MIN_PT:
        r = sum(min(v % g, g - v % g) for v in vals) / len(vals)
        if r < LATTICE_CHANCE_FRACTION * g / 4:
            return g
        g -= LATTICE_STEP_PT
    return None


def hatch_families(segs, g):
    order = sorted(
        (i for i, s in enumerate(segs) if s.kind == "l"), key=lambda i: -segs[i].length
    )
    fams = []
    for i in order:
        s = segs[i]
        a = s.angle % math.pi
        tol = math.atan(2 * g / s.length)
        best = None
        for f in fams:
            d = abs(a - f["ang"])
            d = min(d, math.pi - d)
            if d <= tol + f["tol"] and (best is None or d < best[1]):
                best = (f, d)
        if best:
            best[0]["idx"].append(i)
        else:
            fams.append({"ang": a, "tol": tol, "idx": [i]})
    for f in fams:
        vx = vy = 0.0
        for i in f["idx"]:
            s = segs[i]
            vx += s.length * math.cos(2 * (s.angle % math.pi))
            vy += s.length * math.sin(2 * (s.angle % math.pi))
        ang = (math.atan2(vy, vx) / 2) % math.pi
        sin_a, cos_a = math.sin(ang), math.cos(ang)
        rhos = sorted(segs[i].mid_x * sin_a - segs[i].mid_y * cos_a for i in f["idx"])
        lines = [rhos[0]]
        for r in rhos[1:]:
            if r - lines[-1] > g / 6:
                lines.append(r)
        pitch = sorted(lines[k + 1] - lines[k] for k in range(len(lines) - 1))
        f["fill"] = len(lines) >= HATCH_MIN_LINES and pitch[-1] <= DOT_SAMPLE_SPACING_PT
    return fams


def classify_fill(segs):
    "Label each template stroke: struct / hatch / declared. Only hatch is 'fill'."
    g = lattice_fit(segs)
    fams = hatch_families(segs, g if g else 0.02)
    roles = ["struct"] * len(segs)
    for i, s in enumerate(segs):
        if s.color and s.color[1] is not None:
            roles[i] = "declared"
    for f in fams:
        if f["fill"]:
            for i in f["idx"]:
                if roles[i] == "struct":
                    roles[i] = "hatch"
    return roles


def _seg_ends(s):
    hx = math.cos(s.angle) * s.length / 2
    hy = math.sin(s.angle) * s.length / 2
    return [(s.mid_x - hx, s.mid_y - hy), (s.mid_x + hx, s.mid_y + hy)]


def chains_of(segs):
    "Group end-connected strokes into maximal polylines (walking closed rings too)."
    node = {}
    for s in segs:
        for p in _seg_ends(s):
            node.setdefault((round(p[0] / GLUE_PT), round(p[1] / GLUE_PT)), len(node))
    deg = defaultdict(int)
    adj = defaultdict(list)
    for k, s in enumerate(segs):
        a, b = (
            node[(round(p[0] / GLUE_PT), round(p[1] / GLUE_PT))] for p in _seg_ends(s)
        )
        deg[a] += 1
        deg[b] += 1
        adj[a].append((k, b))
        adj[b].append((k, a))
    out = []
    used = set()
    for start in range(len(node)):
        if deg[start] == 2:
            continue
        for e0, nxt in adj[start]:
            if e0 in used:
                continue
            used.add(e0)
            run = [e0]
            cur, prev = nxt, e0
            while deg[cur] == 2:
                nex = next((e for e in adj[cur] if e[0] != prev), None)
                if nex is None or nex[0] in used:
                    break
                used.add(nex[0])
                run.append(nex[0])
                prev, cur = nex[0], nex[1]
            out.append(run)
    for k, s in enumerate(segs):
        if k in used:
            continue
        used.add(k)
        run = [k]
        a, b = (
            node[(round(p[0] / GLUE_PT), round(p[1] / GLUE_PT))] for p in _seg_ends(s)
        )
        cur, prev = b, k
        while cur != a:
            nex = next((e for e in adj[cur] if e[0] != prev and e[0] not in used), None)
            if nex is None:
                break
            used.add(nex[0])
            run.append(nex[0])
            prev, cur = nex[0], nex[1]
        out.append(run)
    return out


def _is_point(dots):
    "A chain that samples to one spot (a collapsed zero-size curve) is not structure."
    xs = [d[0] for d in dots]
    ys = [d[1] for d in dots]
    return max(xs) - min(xs) < POINT_EPS_PT and max(ys) - min(ys) < POINT_EPS_PT


def build_chains(segs, cx, cy):
    "The template's chains, centred like its dots; each tagged fill (all-hatch) or structural."
    roles = classify_fill(segs)
    chains = []
    for run in chains_of(segs):
        dots = [
            (x - cx, y - cy, ang, col)
            for x, y, ang, col in sample_dots([segs[k] for k in run])
        ]
        if _is_point(dots):
            continue
        chains.append({"dots": dots, "fill": all(roles[k] in FILL_ROLES for k in run)})
    return chains


def chains_present(c, ink_index):
    "True iff every structural chain of the match has ink present at the pose (no threshold)."
    page_dots, ink = ink_index["dots"], ink_index["ink"]
    ca, sa = math.cos(c["om"]), math.sin(c["om"])
    s = c["s"]
    for ch in c["chains"]:
        if ch["fill"]:
            continue
        for ox, oy, ang, col in ch["dots"]:
            x = c["cx"] + (ox * ca - oy * sa) * s
            y = c["cy"] + (ox * sa + oy * ca) * s
            i, _ = _nearest_ink(x, y, (ang + c["om"]) % math.pi, col, page_dots, ink)
            if i < 0:
                return False
    return True


def build_template(segs):
    n = len(segs)
    cx = sum(s.mid_x for s in segs) / n
    cy = sum(s.mid_y for s in segs) / n
    elems = []
    votes = []
    exs = []
    eys = []
    for s in segs:
        off_x, off_y = s.mid_x - cx, s.mid_y - cy
        ca, sa = math.cos(-s.angle), math.sin(-s.angle)
        ux = off_x * ca - off_y * sa
        uy = off_x * sa + off_y * ca
        elems.append(
            (
                s.kind,
                off_x,
                off_y,
                s.angle,
                s.length,
                s.color,
                s.c1_along,
                s.c1_perp,
                s.c2_along,
                s.c2_perp,
            )
        )
        sag_q = round(_sagitta(s.c1_perp, s.c2_perp) / SAGITTA_BUCKET_PT)
        key = VoteKey(s.kind, round(s.length / SEG_LENGTH_BUCKET_PT), s.color, sag_q)
        votes.append(Voter(key, s.angle, ux, uy))
        hx, hy = math.cos(s.angle) * s.length / 2, math.sin(s.angle) * s.length / 2
        exs += [s.mid_x - hx, s.mid_x + hx]
        eys += [s.mid_y - hy, s.mid_y + hy]
    w = max(exs) - min(exs)
    h = max(eys) - min(eys)
    xs = [s.mid_x for s in segs]
    ys = [s.mid_y for s in segs]
    size = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
    dots = [(x - cx, y - cy, ang, col) for x, y, ang, col in sample_dots(segs)]
    return {
        "dots": dots,
        "ink": _ink_grid(dots),
        "cx": cx,
        "cy": cy,
        "chains": build_chains(segs, cx, cy),
        "elems": elems,
        "votes": votes,
        "n": n,
        "size": size,
        "w": w,
        "h": h,
        "bx0": min(exs) - cx,
        "bx1": max(exs) - cx,
        "by0": min(eys) - cy,
        "by1": max(eys) - cy,
    }


def _endpoints(s):
    hx = math.cos(s.angle) * s.length / 2
    hy = math.sin(s.angle) * s.length / 2
    return (s.mid_x - hx, s.mid_y - hy), (s.mid_x + hx, s.mid_y + hy)


def _curve_points(s):
    p0, p3 = _endpoints(s)
    ux, uy = math.cos(s.angle), math.sin(s.angle)
    nx, ny = -uy, ux
    c1 = (
        p0[0] + s.c1_along * ux + s.c1_perp * nx,
        p0[1] + s.c1_along * uy + s.c1_perp * ny,
    )
    c2 = (
        p0[0] + s.c2_along * ux + s.c2_perp * nx,
        p0[1] + s.c2_along * uy + s.c2_perp * ny,
    )
    return p0, c1, c2, p3


def _norm_color(color):
    stroke, fill = color
    if stroke is None and fill is None:
        stroke = (0, 0, 0)
    return (stroke, fill)


def _ink_color(s):
    return _norm_color(s.color)


def sample_dots(segs, spacing=None):
    if spacing is None:
        spacing = DOT_SAMPLE_SPACING_PT
    dots = []
    for s in segs:
        col = _ink_color(s)
        if s.kind == "c":
            p0, c1, c2, p3 = _curve_points(s)
            poly = math.dist(p0, c1) + math.dist(c1, c2) + math.dist(c2, p3)
            arc = (s.length + poly) / 2
            n = max(3, int(arc / spacing) + 1)
            for i in range(n):
                t = i / (n - 1)
                mt = 1 - t
                x = (
                    mt**3 * p0[0]
                    + 3 * mt**2 * t * c1[0]
                    + 3 * mt * t**2 * c2[0]
                    + t**3 * p3[0]
                )
                y = (
                    mt**3 * p0[1]
                    + 3 * mt**2 * t * c1[1]
                    + 3 * mt * t**2 * c2[1]
                    + t**3 * p3[1]
                )
                dx = (
                    3 * mt**2 * (c1[0] - p0[0])
                    + 6 * mt * t * (c2[0] - c1[0])
                    + 3 * t**2 * (p3[0] - c2[0])
                )
                dy = (
                    3 * mt**2 * (c1[1] - p0[1])
                    + 6 * mt * t * (c2[1] - c1[1])
                    + 3 * t**2 * (p3[1] - c2[1])
                )
                ang = math.atan2(dy, dx) % math.pi if (dx or dy) else s.angle % math.pi
                dots.append((x, y, ang, col))
        else:
            (x0, y0), (x1, y1) = _endpoints(s)
            ang = s.angle % math.pi
            n = max(2, int(s.length / spacing) + 1)
            for i in range(n):
                t = i / (n - 1)
                dots.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, ang, col))
    return dots


def _dot_grid(dots, cell=None):
    if cell is None:
        cell = INK_GRID_CELL_PT
    g = defaultdict(list)
    for i, d in enumerate(dots):
        g[(int(d[0] // cell), int(d[1] // cell))].append(i)
    return g


def _ink_grid(dots, cell=None):
    if cell is None:
        cell = INK_GRID_CELL_PT
    g = defaultdict(list)
    for i, d in enumerate(dots):
        g[(d[3], int(d[0] // cell), int(d[1] // cell))].append(i)
    return g


def _nearest_ink(x, y, ang, col, dots, ink, cell=None):
    if cell is None:
        cell = INK_GRID_CELL_PT
    best = DOT_MATCH_RADIUS_PT
    best_sq = best * best
    best_i = -1
    best_d = DOT_MATCH_RADIUS_PT
    r = int(DOT_MATCH_RADIUS_PT // cell) + 1
    gx, gy = int(x // cell), int(y // cell)
    for gcx in range(gx - r, gx + r + 1):
        for gcy in range(gy - r, gy + r + 1):
            for i in ink.get((col, gcx, gcy), ()):
                d = dots[i]
                dx, dy = d[0] - x, d[1] - y
                dist_sq = dx * dx + dy * dy
                if dist_sq >= best_sq:
                    continue
                adiff = abs(d[2] - ang)
                adiff = min(adiff, math.pi - adiff)
                dist = math.sqrt(dist_sq)
                cost = dist + TANGENT_PENALTY_PT_PER_RAD * adiff
                if cost < best:
                    best = cost
                    best_sq = best * best
                    best_i = i
                    best_d = dist
    return best_i, best_d


def _solve3(m, v):
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(det) < 1e-12:
        return None
    x = (
        v[0] * (e * i - f * h) - b * (v[1] * i - f * v[2]) + c * (v[1] * h - e * v[2])
    ) / det
    y = (
        a * (v[1] * i - f * v[2]) - v[0] * (d * i - f * g) + c * (d * v[2] - v[1] * g)
    ) / det
    z = (
        a * (e * v[2] - v[1] * h) - b * (d * v[2] - v[1] * g) + v[0] * (d * h - e * g)
    ) / det
    return x, y, z


def _refine(cx, cy, om, tmpl, page_dots, ink):
    s = 1.0
    ca, sa = math.cos(om), math.sin(om)
    for _ in range(REFINE_MAX_ITERS):
        A = [[1e-9, 0.0, 0.0], [0.0, 1e-9, 0.0], [0.0, 0.0, 1e-9]]
        b = [0.0, 0.0, 0.0]
        nm = 0
        for ox, oy, ang, col in tmpl["dots"]:
            rx = (ox * ca - oy * sa) * s
            ry = (ox * sa + oy * ca) * s
            X = cx + rx
            Y = cy + ry
            i, _ = _nearest_ink(X, Y, (ang + om) % math.pi, col, page_dots, ink)
            if i < 0:
                continue
            d = page_dots[i]
            nx, ny = -math.sin(d[2]), math.cos(d[2])
            rn = (d[0] - X) * nx + (d[1] - Y) * ny
            row = (nx, ny, nx * rx + ny * ry)
            for u in range(3):
                b[u] += rn * row[u]
                for w in range(3):
                    A[u][w] += row[u] * row[w]
            nm += 1
        if nm < 4:
            break
        sol = _solve3(A, b)
        if sol is None:
            break
        tx, ty, ds = sol
        ds = max(-FIT_SCALE_STEP_CAP, min(FIT_SCALE_STEP_CAP, ds))
        cx += tx
        cy += ty
        s = max(FIT_SCALE_MIN, min(FIT_SCALE_MAX, s * (1.0 + ds)))
        if math.hypot(tx, ty) < 0.01 and abs(ds) < 0.005:
            break
    return cx, cy, s


def _grade(cx, cy, om, s, tmpl, page_dots, ink):
    ca, sa = math.cos(om), math.sin(om)
    tdots = tmpl["dots"]
    n = len(tdots)
    if not n:
        return 0.0, 0.0, set()
    total = 0.0
    hits = 0
    matched = set()
    for ox, oy, ang, col in tdots:
        i, dist = _nearest_ink(
            cx + (ox * ca - oy * sa) * s,
            cy + (ox * sa + oy * ca) * s,
            (ang + om) % math.pi,
            col,
            page_dots,
            ink,
        )
        if i >= 0:
            hits += 1
            matched.add(i)
            total += 1.0 - dist / DOT_MATCH_RADIUS_PT
    return total / n, hits / n, matched


def _recall(cx, cy, om, tmpl, page_dots, ink, stride=1, floor=0.0):
    ca, sa = math.cos(om), math.sin(om)
    tdots = tmpl["dots"][::stride] if stride > 1 else tmpl["dots"]
    n = len(tdots)
    if not n:
        return 0.0, set()
    hits = 0
    matched = set()
    for k, (ox, oy, ang, col) in enumerate(tdots):
        i, _ = _nearest_ink(
            cx + ox * ca - oy * sa,
            cy + ox * sa + oy * ca,
            (ang + om) % math.pi,
            col,
            page_dots,
            ink,
        )
        if i >= 0:
            hits += 1
            matched.add(i)
        elif hits + (n - k - 1) < floor * n:
            return 0.0, matched
    return hits / n, matched


def _footprint(cx, cy, om, s, tmpl, page_dots, grid, cell=None):
    if cell is None:
        cell = INK_GRID_CELL_PT
    bx0, bx1 = tmpl["bx0"] - DOT_MATCH_RADIUS_PT, tmpl["bx1"] + DOT_MATCH_RADIUS_PT
    by0, by1 = tmpl["by0"] - DOT_MATCH_RADIUS_PT, tmpl["by1"] + DOT_MATCH_RADIUS_PT
    R = math.hypot(max(abs(bx0), abs(bx1)), max(abs(by0), abs(by1))) * s
    ca, sa = math.cos(-om), math.sin(-om)
    tdots = tmpl["dots"]
    tink = tmpl["ink"]
    foot = set()
    expl = set()
    for gx in range(int((cx - R) // cell), int((cx + R) // cell) + 1):
        for gy in range(int((cy - R) // cell), int((cy + R) // cell) + 1):
            for i in grid.get((gx, gy), ()):
                d = page_dots[i]
                dx, dy = d[0] - cx, d[1] - cy
                ux = (dx * ca - dy * sa) / s
                uy = (dx * sa + dy * ca) / s
                if not (bx0 <= ux <= bx1 and by0 <= uy <= by1):
                    continue
                foot.add(i)
                j, _ = _nearest_ink(ux, uy, (d[2] - om) % math.pi, d[3], tdots, tink)
                if j >= 0:
                    expl.add(i)
    return foot, expl


def arbitrate(cands):
    cands = sorted(cands, key=lambda c: (-len(c["expl"]), -c["grade"]))
    claimed = set()
    kept = []
    for c in cands:
        matched = c["matched"]
        if not matched:
            continue
        novel = len(matched - claimed) / len(matched)
        if novel < MIN_NOVEL_INK_FRACTION:
            continue
        c["score"] = c["grade"]
        claimed |= matched | c["expl"]
        kept.append(c)
    return kept


def seg_index(segs):
    idx = defaultdict(list)
    for s in segs:
        idx[
            (
                s.kind,
                _ink_color(s),
                int(s.mid_x // VERIFY_GRID_CELL_PT),
                int(s.mid_y // VERIFY_GRID_CELL_PT),
            )
        ].append(s)
    return idx


def verify_cand(c, elems, sidx):
    ca, sa = math.cos(c["om"]), math.sin(c["om"])
    sc = c["s"]
    miss = []
    res = []
    for k, e in enumerate(elems):
        kind, ox, oy, tang, tlen = e[0], e[1], e[2], e[3], e[4]
        col = _norm_color(e[5])
        X = c["cx"] + (ox * ca - oy * sa) * sc
        Y = c["cy"] + (ox * sa + oy * ca) * sc
        ang = (tang + c["om"]) % math.pi
        ln = tlen * sc
        gx, gy = int(X // VERIFY_GRID_CELL_PT), int(Y // VERIFY_GRID_CELL_PT)
        best = -1.0
        for dgx in (-1, 0, 1):
            for dgy in (-1, 0, 1):
                for p in sidx.get((kind, col, gx + dgx, gy + dgy), ()):
                    dx, dy = p.mid_x - X, p.mid_y - Y
                    d = math.hypot(dx, dy)
                    if d > VERIFY_MIDPOINT_TOL_PT:
                        continue
                    if abs(p.length - ln) > VERIFY_LENGTH_TOL_PT:
                        continue
                    ad = abs(p.angle % math.pi - ang)
                    ad = min(ad, math.pi - ad)
                    if ad > VERIFY_ANGLE_TOL_RAD:
                        continue
                    if best < 0 or d < best:
                        best = d
        if best < 0:
            miss.append(k)
        else:
            res.append(best)
    return miss, res


def verify_exact(cands, page_segs):
    sidx = seg_index(page_segs)
    for c in cands:
        miss, res = verify_cand(c, c["elems"], sidx)
        c["exact_n"] = len(c["elems"])
        c["exact_miss"] = miss
        c["exact_res"] = res


def stamp_filter(cands):
    if len(cands) < STAMP_MIN_POPULATION:
        return cands, []
    fracs = sorted(1.0 - len(c["exact_miss"]) / c["exact_n"] for c in cands)
    if fracs[len(fracs) // 2] < 1.0:
        return cands, []
    kept = [c for c in cands if not c["exact_miss"]]
    demoted = [c for c in cands if c["exact_miss"]]
    return kept, demoted


def reflect_segs(segs):
    return [
        Seg(
            s.kind,
            s.mid_x,
            -s.mid_y,
            -s.angle,
            s.length,
            s.color,
            s.c1_along,
            -s.c1_perp,
            s.c2_along,
            -s.c2_perp,
        )
        for s in segs
    ]


def _index_votes(segs):
    idx = defaultdict(list)
    for s in segs:
        len_q = round(s.length / SEG_LENGTH_BUCKET_PT)
        sag = _sagitta(s.c1_perp, s.c2_perp)
        idx[(s.kind, len_q, s.color, round(sag / SAGITTA_BUCKET_PT))].append(
            (s.mid_x, s.mid_y, s.angle)
        )
        idx[(s.kind, len_q, s.color, round(-sag / SAGITTA_BUCKET_PT))].append(
            (s.mid_x, s.mid_y, s.angle + math.pi)
        )
    return idx


def build_ink_index(page_segs):
    dots = sample_dots(page_segs)
    return {
        "vidx": _index_votes(page_segs),
        "dots": dots,
        "grid": _dot_grid(dots),
        "ink": _ink_grid(dots),
    }


def _omega_clusters(votes, min_votes, max_clusters=4):
    by_angle = sorted(votes, key=lambda v: v[2])
    n = len(by_angle)
    alive = [True] * n
    remaining = n
    clusters = []
    while len(clusters) < max_clusters and remaining >= min_votes:
        alive_idx = [i for i in range(n) if alive[i]]
        m = len(alive_idx)
        angles = [by_angle[i][2] for i in alive_idx]
        angles += [a + TAU for a in angles]
        best_start, best_len = 0, 0
        j = 0
        for i in range(m):
            if j < i:
                j = i
            while j < i + m and angles[j] - angles[i] <= ROTATION_CLUSTER_TOL_RAD:
                j += 1
            if j - i > best_len:
                best_len, best_start = j - i, i
        if best_len < min_votes:
            break
        picked = [alive_idx[k % m] for k in range(best_start, best_start + best_len)]
        clusters.append([by_angle[i] for i in picked])
        for i in picked:
            alive[i] = False
        remaining -= best_len
    return clusters


def _voter_cost(voter, vidx):
    k = voter.key
    return sum(
        len(vidx.get((k.kind, k.length_q + dq, k.color, k.sagitta_q + dsq), ()))
        for dq in (-1, 0, 1)
        for dsq in (-1, 0, 1)
    )


def _select_voters(votes, vidx):
    cheapest_first = sorted((_voter_cost(v, vidx), i) for i, v in enumerate(votes))
    kept = set()
    spent = 0
    for cost, i in cheapest_first:
        if len(kept) >= MIN_VOTER_SEGS and spent + cost > MAX_TOTAL_VOTES:
            break
        kept.add(i)
        spent += cost
    return [v for i, v in enumerate(votes) if i in kept]


def _pose_seen(seen, cx, cy, om):
    gx, gy = int(cx // VOTE_GRID_CELL_PT), int(cy // VOTE_GRID_CELL_PT)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for px, py, pom in seen.get((gx + dx, gy + dy), ()):
                d = abs(om - pom) % TAU
                if min(d, TAU - d) > ROTATION_CLUSTER_TOL_RAD:
                    continue
                if math.hypot(px - cx, py - cy) <= VOTE_GRID_CELL_PT / 2:
                    return True
    seen[(gx, gy)].append((cx, cy, om))
    return False


def match(ink_index, tmpl, tick=None):
    if tmpl["n"] < 2:
        return []

    vidx = ink_index["vidx"]
    page_dots = ink_index["dots"]
    grid = ink_index["grid"]
    ink = ink_index["ink"]

    votes = _select_voters(tmpl["votes"], vidx)
    if len(votes) > MAX_VOTER_SEGS:
        votes = sorted(votes, key=lambda v: -v.key.length_q)[:MAX_VOTER_SEGS]

    min_votes = max(3, int(POSE_QUORUM_FRACTION * len(votes)))

    seen = defaultdict(list)
    acc = defaultdict(list)
    for (kind, len_q, color, sag_q), angle_tmpl, ux, uy in votes:
        for dq in (-1, 0, 1):
            for dsq in (-1, 0, 1):
                for mid_x, mid_y, angle_page in vidx.get(
                    (kind, len_q + dq, color, sag_q + dsq), ()
                ):
                    ca, sa = math.cos(angle_page), math.sin(angle_page)
                    cx = mid_x - (ux * ca - uy * sa)
                    cy = mid_y - (ux * sa + uy * ca)
                    om = (angle_page - angle_tmpl) % TAU
                    acc[
                        (round(cx / VOTE_GRID_CELL_PT), round(cy / VOTE_GRID_CELL_PT))
                    ].append((cx, cy, om))

    props = []
    for gx, gy in list(acc.keys()):
        nbr = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nbr += acc.get((gx + dx, gy + dy), [])
        if len(nbr) < min_votes:
            continue
        for grp in _omega_clusters(nbr, min_votes):
            cx = sum(v[0] for v in grp) / len(grp)
            cy = sum(v[1] for v in grp) / len(grp)
            om = (
                math.atan2(
                    sum(math.sin(v[2]) for v in grp), sum(math.cos(v[2]) for v in grp)
                )
                % TAU
            )
            props.append((len(grp), cx, cy, om))

    props.sort(key=lambda p: -p[0])
    cands = []
    for pi, (support, cx, cy, om) in enumerate(props):
        if tick:
            tick(pi + 1, len(props))
        if _pose_seen(seen, cx, cy, om):
            continue
        coarse, _ = _recall(
            cx,
            cy,
            om,
            tmpl,
            page_dots,
            ink,
            stride=COARSE_DOT_STRIDE,
            floor=COARSE_RECALL_TARGET - COARSE_RECALL_SLACK,
        )
        if coarse < COARSE_RECALL_TARGET - COARSE_RECALL_SLACK:
            continue
        cx, cy, s = _refine(cx, cy, om, tmpl, page_dots, ink)
        coverage, recall, matched = _grade(cx, cy, om, s, tmpl, page_dots, ink)
        if recall < MIN_MATCHED_DOT_FRACTION:
            continue
        grade = coverage / recall
        if grade < MIN_MATCHED_FIT_QUALITY:
            continue
        foot, expl = _footprint(cx, cy, om, s, tmpl, page_dots, grid)
        cands.append(
            {
                "cx": cx,
                "cy": cy,
                "om": om,
                "s": s,
                "grade": grade,
                "recall": recall,
                "matched": matched,
                "foot": foot,
                "expl": expl,
                "elems": tmpl["elems"],
            }
        )
    return cands
