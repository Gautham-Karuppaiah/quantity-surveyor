import json
import math
from collections import defaultdict

import fitz

TAU = 2 * math.pi

QLEN = 1.0
LTOL = 2.0
CELL = 2.0
POS_TOL = 0.5
TH_TOL = 0.10
OM_TOL = 0.10
ACCEPT = 0.9
COL_Q = 12.0
MAX_VOTERS = 24
PRECISION = 0.85


def qcol(c):
    if c is None:
        return None
    return tuple(round(x * COL_Q) for x in c)


def _seg(typ, p1, p2, col):
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    L = math.hypot(dx, dy)
    if L < 1e-6:
        return None
    return (typ, (x1 + x2) / 2, (y1 + y2) / 2, math.atan2(dy, dx), L, col)


def extract_segments(page):
    mat = page.rotation_matrix

    def T(p):
        q = p * mat
        return (q.x, q.y)

    segs = []
    for path in page.get_drawings():
        col = (qcol(path["color"]), qcol(path["fill"]))
        for it in path["items"]:
            op = it[0]
            if op == "l":
                s = _seg("l", T(it[1]), T(it[2]), col)
                if s:
                    segs.append(s)
            elif op == "c":
                s = _seg("c", T(it[1]), T(it[4]), col)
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
                    s = _seg("l", pts[i], pts[(i + 1) % 4], col)
                    if s:
                        segs.append(s)
            elif op == "qu":
                q = it[1]
                pts = [T(q.ul), T(q.ur), T(q.lr), T(q.ll)]
                for i in range(4):
                    s = _seg("l", pts[i], pts[(i + 1) % 4], col)
                    if s:
                        segs.append(s)
    return segs


def segments_in_box_split(segs, box):
    x0, y0, x1, y1 = box
    inside, edge = [], []
    for s in segs:
        _, mx, my, th, L, _ = s
        hx = math.cos(th) * L / 2
        hy = math.sin(th) * L / 2
        a_in = x0 <= mx - hx <= x1 and y0 <= my - hy <= y1
        b_in = x0 <= mx + hx <= x1 and y0 <= my + hy <= y1
        if a_in and b_in:
            inside.append(s)
        elif a_in or b_in or (x0 <= mx <= x1 and y0 <= my <= y1):
            edge.append(s)
    return inside, edge


def segments_in_box(segs, box):
    return segments_in_box_split(segs, box)[0]


def _retup(col):
    return tuple(None if c is None else tuple(c) for c in col)


def serialize(segs):
    return json.dumps(segs).encode()


def deserialize(data):
    raw = json.loads(data)
    return [(t, mx, my, th, L, _retup(col)) for t, mx, my, th, L, col in raw]


def build_template(segs):
    n = len(segs)
    cx = sum(s[1] for s in segs) / n
    cy = sum(s[2] for s in segs) / n
    elems = []
    votes = []
    exs = []
    eys = []
    for typ, mx, my, th, L, col in segs:
        ox, oy = mx - cx, my - cy
        ca, sa = math.cos(-th), math.sin(-th)
        ux = ox * ca - oy * sa
        uy = ox * sa + oy * ca
        elems.append((typ, ox, oy, th, L, col))
        votes.append(((typ, round(L / QLEN), col), th, ux, uy))
        hx, hy = math.cos(th) * L / 2, math.sin(th) * L / 2
        exs += [mx - hx, mx + hx]
        eys += [my - hy, my + hy]
    w = max(exs) - min(exs)
    h = max(eys) - min(eys)
    xs = [s[1] for s in segs]
    ys = [s[2] for s in segs]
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


def _index_votes(segs):
    idx = defaultdict(list)
    for typ, mx, my, th, L, col in segs:
        key = (typ, round(L / QLEN), col)
        idx[key].append((mx, my, th))
        idx[key].append((mx, my, th + math.pi))
    return idx


def _index_pos(segs, cell):
    g = defaultdict(list)
    for s in segs:
        g[(int(s[1] // cell), int(s[2] // cell))].append(s)
    return g


def _verify(cx, cy, om, tmpl, posg, cell):
    ca, sa = math.cos(om), math.sin(om)
    matched = 0
    for typ, ox, oy, th, L, col in tmpl["elems"]:
        px = cx + (ox * ca - oy * sa)
        py = cy + (ox * sa + oy * ca)
        pth = th + om
        found = False
        gx0 = int((px - POS_TOL) // cell)
        gx1 = int((px + POS_TOL) // cell)
        gy0 = int((py - POS_TOL) // cell)
        gy1 = int((py + POS_TOL) // cell)
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                for t2, mx, my, th2, L2, c2 in posg.get((gx, gy), ()):
                    if t2 != typ or c2 != col or abs(L2 - L) > LTOL:
                        continue
                    if (mx - px) ** 2 + (my - py) ** 2 > POS_TOL**2:
                        continue
                    d = abs((th2 - pth) % math.pi)
                    if min(d, math.pi - d) > TH_TOL:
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
            for _t, mx, my, th, L, _c in posg.get((gx, gy), ()):
                hx = math.cos(th) * L / 2
                hy = math.sin(th) * L / 2

                ax = mx - hx
                ay = my - hy
                bx = mx + hx
                by = my + hy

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
        while j < i + n and angs[j] - angs[i] <= OM_TOL:
            j += 1
        if j - i > best_n:
            best_n, best_i = j - i, i
    return ext[best_i : best_i + best_n]


def build_page_index(page_segs):
    return (_index_votes(page_segs), _index_pos(page_segs, max(POS_TOL, CELL)))


def match(page_index, tmpl, accept=ACCEPT):
    if tmpl["n"] < 2:
        return []

    vidx, posg = page_index

    votes = tmpl["votes"]
    if len(votes) > MAX_VOTERS:
        votes = sorted(votes, key=lambda v: -v[0][1])[:MAX_VOTERS]

    min_votes = max(3, int(0.4 * len(votes)))

    acc = defaultdict(list)
    for (typ, Lq, col), th_i, ux, uy in votes:
        for dq in (-1, 0, 1):
            for mx, my, th_p in vidx.get((typ, Lq + dq, col), ()):
                ca, sa = math.cos(th_p), math.sin(th_p)
                cx = mx - (ux * ca - uy * sa)
                cy = my - (ux * sa + uy * ca)
                om = (th_p - th_i) % TAU
                acc[(round(cx / CELL), round(cy / CELL))].append((cx, cy, om))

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
        score = _verify(cx, cy, om, tmpl, posg, max(POS_TOL, CELL))
        if score >= accept:
            sfoot = _footprint_count(cx, cy, om, tmpl, posg, max(POS_TOL, CELL))
            if sfoot and score * tmpl["n"] / sfoot < PRECISION:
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
