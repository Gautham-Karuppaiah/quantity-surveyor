import json
import math
from collections import defaultdict
from typing import NamedTuple

import fitz

TAU = 2 * math.pi

LENGTH_QUANT = 1.0
VOTE_CELL = 2.0
ROTATION_TOL = 0.10
COLOR_QUANT = 12.0
MAX_VOTERS = 24
VOTE_BUDGET = 50000
VOTER_FLOOR = 6
SAGITTA_QUANT = 1.0
QUORUM_FRACTION = 0.25
DOT_SPACING = 0.5
DIST_CAP = 1.25
DIRECTION_WEIGHT = 2.0
RECALL_MIN = 0.92
GRADE_MIN = 0.85
PRECISION_MIN = 0.0
NOVELTY_MIN = 0.5
COARSE_STRIDE = 5
COARSE_SLACK = 0.15
GRID_CELL = 2.0
REFINE_ITERS = 3
SCALE_MIN = 0.75
SCALE_MAX = 1.3
SCALE_STEP = 0.1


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
    return tuple(round(x * COLOR_QUANT) for x in c)


def _seg(kind, p1, p2, color, ctrl=(0.0, 0.0, 0.0, 0.0)):
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < DOT_SPACING:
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


def build_template(segs):
    pruned = [s for s in segs if s.length >= DOT_SPACING]
    if len(pruned) >= 2:
        segs = pruned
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
        sag_q = round(_sagitta(s.c1_perp, s.c2_perp) / SAGITTA_QUANT)
        key = VoteKey(s.kind, round(s.length / LENGTH_QUANT), s.color, sag_q)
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


def _ink_color(s):
    stroke, fill = s.color
    if stroke is None and fill is None:
        stroke = (0, 0, 0)
    return (stroke, fill)


def sample_dots(segs, spacing=None):
    if spacing is None:
        spacing = DOT_SPACING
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
        cell = GRID_CELL
    g = defaultdict(list)
    for i, d in enumerate(dots):
        g[(int(d[0] // cell), int(d[1] // cell))].append(i)
    return g


def _ink_grid(dots, cell=None):
    if cell is None:
        cell = GRID_CELL
    g = defaultdict(list)
    for i, d in enumerate(dots):
        g[(d[3], int(d[0] // cell), int(d[1] // cell))].append(i)
    return g


def _nearest_ink(x, y, ang, col, dots, ink, cell=None):
    if cell is None:
        cell = GRID_CELL
    best = DIST_CAP
    best_sq = best * best
    best_i = -1
    r = int(DIST_CAP // cell) + 1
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
                cost = math.sqrt(dist_sq) + DIRECTION_WEIGHT * adiff
                if cost < best:
                    best = cost
                    best_sq = best * best
                    best_i = i
    return best_i


def _nearest_dist(x, y, ang, col, dots, ink, cell=None):
    if cell is None:
        cell = GRID_CELL
    best = DIST_CAP
    best_sq = best * best
    best_i = -1
    best_d = DIST_CAP
    r = int(DIST_CAP // cell) + 1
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
                cost = dist + DIRECTION_WEIGHT * adiff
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
    for _ in range(REFINE_ITERS):
        A = [[1e-9, 0.0, 0.0], [0.0, 1e-9, 0.0], [0.0, 0.0, 1e-9]]
        b = [0.0, 0.0, 0.0]
        nm = 0
        for ox, oy, ang, col in tmpl["dots"]:
            rx = (ox * ca - oy * sa) * s
            ry = (ox * sa + oy * ca) * s
            X = cx + rx
            Y = cy + ry
            i = _nearest_ink(X, Y, (ang + om) % math.pi, col, page_dots, ink)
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
        ds = max(-SCALE_STEP, min(SCALE_STEP, ds))
        cx += tx
        cy += ty
        s = max(SCALE_MIN, min(SCALE_MAX, s * (1.0 + ds)))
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
        i, dist = _nearest_dist(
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
            total += 1.0 - dist / DIST_CAP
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
        i = _nearest_ink(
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
        cell = GRID_CELL
    bx0, bx1 = tmpl["bx0"] - DIST_CAP, tmpl["bx1"] + DIST_CAP
    by0, by1 = tmpl["by0"] - DIST_CAP, tmpl["by1"] + DIST_CAP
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
                j = _nearest_ink(ux, uy, (d[2] - om) % math.pi, d[3], tdots, tink)
                if j >= 0:
                    expl.add(i)
    return foot, expl


def arbitrate(cands):
    def prec0(c):
        return len(c["expl"]) / len(c["foot"]) if c["foot"] else 1.0

    cands = sorted(cands, key=lambda c: (-min(c["recall"], prec0(c)), -len(c["expl"])))
    claimed = set()
    kept = []
    for c in cands:
        matched = c["matched"]
        if not matched:
            continue
        novel = len(matched - claimed) / len(matched)
        if novel < NOVELTY_MIN:
            continue
        foot = c["foot"] - claimed
        expl = c["expl"] - claimed
        prec = len(expl) / len(foot) if foot else 1.0
        if prec < PRECISION_MIN:
            continue
        c["score"] = min(c["recall"], prec)
        claimed |= matched | c["expl"]
        kept.append(c)
    return kept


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
        len_q = round(s.length / LENGTH_QUANT)
        sag = _sagitta(s.c1_perp, s.c2_perp)
        idx[(s.kind, len_q, s.color, round(sag / SAGITTA_QUANT))].append(
            (s.mid_x, s.mid_y, s.angle)
        )
        idx[(s.kind, len_q, s.color, round(-sag / SAGITTA_QUANT))].append(
            (s.mid_x, s.mid_y, s.angle + math.pi)
        )
    return idx


def build_page_index(page_segs):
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
            while j < i + m and angles[j] - angles[i] <= ROTATION_TOL:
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
        if len(kept) >= VOTER_FLOOR and spent + cost > VOTE_BUDGET:
            break
        kept.add(i)
        spent += cost
    return [v for i, v in enumerate(votes) if i in kept]


def _pose_seen(seen, cx, cy, om):
    gx, gy = int(cx // VOTE_CELL), int(cy // VOTE_CELL)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for px, py, pom in seen.get((gx + dx, gy + dy), ()):
                d = abs(om - pom) % TAU
                if min(d, TAU - d) > ROTATION_TOL:
                    continue
                if math.hypot(px - cx, py - cy) <= VOTE_CELL / 2:
                    return True
    seen[(gx, gy)].append((cx, cy, om))
    return False


def match(page_index, tmpl):
    if tmpl["n"] < 2:
        return []

    vidx = page_index["vidx"]
    page_dots = page_index["dots"]
    grid = page_index["grid"]
    ink = page_index["ink"]

    votes = _select_voters(tmpl["votes"], vidx)
    if len(votes) > MAX_VOTERS:
        votes = sorted(votes, key=lambda v: -v.key.length_q)[:MAX_VOTERS]

    min_votes = max(3, int(QUORUM_FRACTION * len(votes)))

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
                    acc[(round(cx / VOTE_CELL), round(cy / VOTE_CELL))].append(
                        (cx, cy, om)
                    )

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
    cand = []
    for support, cx, cy, om in props:
        if _pose_seen(seen, cx, cy, om):
            continue
        coarse, _ = _recall(
            cx,
            cy,
            om,
            tmpl,
            page_dots,
            ink,
            stride=COARSE_STRIDE,
            floor=RECALL_MIN - COARSE_SLACK,
        )
        if coarse < RECALL_MIN - COARSE_SLACK:
            continue
        cx, cy, s = _refine(cx, cy, om, tmpl, page_dots, ink)
        grade, recall, matched = _grade(cx, cy, om, s, tmpl, page_dots, ink)
        if grade < GRADE_MIN:
            continue
        foot, expl = _footprint(cx, cy, om, s, tmpl, page_dots, grid)
        cand.append(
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
            }
        )
    return cand
