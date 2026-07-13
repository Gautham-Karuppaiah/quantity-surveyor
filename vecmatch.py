import json
import math
from collections import defaultdict
from typing import NamedTuple

import fitz

TAU = 2 * math.pi

LENGTH_QUANT = 1.0
LENGTH_TOL = 2.0
VOTE_CELL = 2.0
POS_TOL = 0.5
ANGLE_TOL = 0.10
ROTATION_TOL = 0.10
RECALL_ACCEPT = 0.9
COLOR_QUANT = 12.0
MAX_VOTERS = 24
MIN_PRECISION = 0.85
SAGITTA_QUANT = 1.0
CONTROL_TOL = 1.5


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
        sag_q = round(_sagitta(s.c1_perp, s.c2_perp) / SAGITTA_QUANT)
        key = (s.kind, round(s.length / LENGTH_QUANT), s.color, sag_q)
        votes.append((key, s.angle, ux, uy))
        hx, hy = math.cos(s.angle) * s.length / 2, math.sin(s.angle) * s.length / 2
        exs += [s.mid_x - hx, s.mid_x + hx]
        eys += [s.mid_y - hy, s.mid_y + hy]
    w = max(exs) - min(exs)
    h = max(eys) - min(eys)
    xs = [s.mid_x for s in segs]
    ys = [s.mid_y for s in segs]
    size = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
    return {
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


def _index_pos(segs, cell):
    g = defaultdict(list)
    for s in segs:
        g[(int(s.mid_x // cell), int(s.mid_y // cell))].append(s)
    return g


def _verify(cx, cy, om, tmpl, posg, cell):
    ca, sa = math.cos(om), math.sin(om)
    matched = 0
    for kind, off_x, off_y, angle, length, color, c1a, c1p, c2a, c2p in tmpl["elems"]:
        px = cx + (off_x * ca - off_y * sa)
        py = cy + (off_x * sa + off_y * ca)
        pth = angle + om
        found = False
        gx0 = int((px - POS_TOL) // cell)
        gx1 = int((px + POS_TOL) // cell)
        gy0 = int((py - POS_TOL) // cell)
        gy1 = int((py + POS_TOL) // cell)
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                for s2 in posg.get((gx, gy), ()):
                    if (
                        s2.kind != kind
                        or s2.color != color
                        or abs(s2.length - length) > LENGTH_TOL
                    ):
                        continue
                    if (s2.mid_x - px) ** 2 + (s2.mid_y - py) ** 2 > POS_TOL**2:
                        continue
                    d = abs((s2.angle - pth) % math.pi)
                    if min(d, math.pi - d) > ANGLE_TOL:
                        continue
                    if kind == "c":
                        sd = (s2.angle - pth + math.pi) % TAU - math.pi
                        if abs(sd) > math.pi / 2:
                            e1a, e1p, e2a, e2p = length - c2a, -c2p, length - c1a, -c1p
                        else:
                            e1a, e1p, e2a, e2p = c1a, c1p, c2a, c2p
                        if (
                            abs(s2.c1_along - e1a) > CONTROL_TOL
                            or abs(s2.c1_perp - e1p) > CONTROL_TOL
                            or abs(s2.c2_along - e2a) > CONTROL_TOL
                            or abs(s2.c2_perp - e2p) > CONTROL_TOL
                        ):
                            continue
                    found = True
                    break
                if found:
                    break
            if found:
                break
        if found:
            matched += 1
    return matched / tmpl["n"]


def _footprint_count(cx, cy, om, tmpl, posg, cell):
    bx0, bx1 = tmpl["bx0"] - POS_TOL, tmpl["bx1"] + POS_TOL
    by0, by1 = tmpl["by0"] - POS_TOL, tmpl["by1"] + POS_TOL
    R = math.hypot(max(abs(bx0), abs(bx1)), max(abs(by0), abs(by1)))
    ca, sa = math.cos(-om), math.sin(-om)
    gx0 = int((cx - R) // cell)
    gx1 = int((cx + R) // cell)
    gy0 = int((cy - R) // cell)
    gy1 = int((cy + R) // cell)

    cnt = 0
    for gx in range(gx0, gx1 + 1):
        for gy in range(gy0, gy1 + 1):
            for s in posg.get((gx, gy), ()):
                hx = math.cos(s.angle) * s.length / 2
                hy = math.sin(s.angle) * s.length / 2

                ax = s.mid_x - hx
                ay = s.mid_y - hy
                bx = s.mid_x + hx
                by = s.mid_y + hy

                adx = ax - cx
                ady = ay - cy
                bdx = bx - cx
                bdy = by - cy

                aux = adx * ca - ady * sa
                auy = adx * sa + ady * ca
                bux = bdx * ca - bdy * sa
                buy = bdx * sa + bdy * ca

                if (
                    bx0 <= aux <= bx1
                    and by0 <= auy <= by1
                    and bx0 <= bux <= bx1
                    and by0 <= buy <= by1
                ):
                    cnt += 1
    return cnt


def _dominant_omega(votes):
    if not votes:
        return []
    order = sorted(votes, key=lambda v: v[2])
    n = len(order)
    angs = [v[2] for v in order] + [v[2] + TAU for v in order]
    ext = order + order
    best_i, best_n = 0, 0
    j = 0
    for i in range(n):
        if j < i:
            j = i
        while j < i + n and angs[j] - angs[i] <= ROTATION_TOL:
            j += 1
        if j - i > best_n:
            best_n, best_i = j - i, i
    return ext[best_i : best_i + best_n]


def build_page_index(page_segs):
    return (_index_votes(page_segs), _index_pos(page_segs, max(POS_TOL, VOTE_CELL)))


def match(page_index, tmpl, accept=RECALL_ACCEPT):
    if tmpl["n"] < 2:
        return []

    vidx, posg = page_index

    votes = tmpl["votes"]
    if len(votes) > MAX_VOTERS:
        votes = sorted(votes, key=lambda v: -v[0][1])[:MAX_VOTERS]

    min_votes = max(3, int(0.4 * len(votes)))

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

    cand = []
    for gx, gy in list(acc.keys()):
        nbr = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nbr += acc.get((gx + dx, gy + dy), [])
        if len(nbr) < min_votes:
            continue
        grp = _dominant_omega(nbr)
        if len(grp) < min_votes:
            continue
        cx = sum(v[0] for v in grp) / len(grp)
        cy = sum(v[1] for v in grp) / len(grp)
        om = (
            math.atan2(
                sum(math.sin(v[2]) for v in grp), sum(math.cos(v[2]) for v in grp)
            )
            % TAU
        )
        score = _verify(cx, cy, om, tmpl, posg, max(POS_TOL, VOTE_CELL))
        if score >= accept:
            sfoot = _footprint_count(cx, cy, om, tmpl, posg, max(POS_TOL, VOTE_CELL))
            if sfoot and score * tmpl["n"] / sfoot < MIN_PRECISION:
                continue
            cand.append(
                {"cx": cx, "cy": cy, "om": om, "score": score, "votes": len(grp)}
            )

    cand.sort(key=lambda c: (-c["score"], -c["votes"]))
    r2 = (tmpl["size"] * 0.5) ** 2
    keep = []
    for c in cand:
        if all((c["cx"] - k["cx"]) ** 2 + (c["cy"] - k["cy"]) ** 2 > r2 for k in keep):
            keep.append(c)
    return keep
