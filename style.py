"""Trick shots: what a shot DID on its way, read off its finished path.

Every trick is found from the precomputed trajectory (the Prediction), so
the game knows them all before the shot is even shown - the callouts are
just timed to pop as the shot gets there.  Tricks only score when that shot
goes on to hit the target.

    SLINGSHOT / HAIRPIN    whipped round a dark star (deflection > 35 / 110 deg)
    CLOSE CALL             skimmed a deadly core and lived
    SENTINEL DODGE         slipped past the target's guard
    THREAD THE NEEDLE      flew between the twin stars
    MINEFIELD RUN          flew between two mines
    BANK SHOT              bounced off a repulsor and still hit
    GRAVITY ASSIST         a planet bent the shot (> 12 deg)
    DIRECT HIT / BULLSEYE  how it struck
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from physics import (
    BODIES,
    DAY,
    Ephemeris,
    G,
    N_BODIES,
    Prediction,
    hitbox_radius,
)


@dataclass
class Trick:
    t: float                 # when it happened (world time)
    kind: str
    label: str
    points: int
    pos: np.ndarray          # where (world), for the callout


TRICK_COLORS = {
    "slingshot": (255, 170, 80), "hairpin": (255, 120, 60), "close": (255, 90, 110),
    "dodge": (255, 110, 120), "needle": (200, 140, 255), "mines": (255, 210, 80),
    "bank": (110, 225, 255), "assist": (120, 220, 255), "direct": (255, 236, 160),
    "bullseye": (255, 236, 160), "oneshot": (255, 220, 90),
}


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.hypot(*a)), float(np.hypot(*b))
    if na == 0 or nb == 0:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b) / (na * nb)))))


def _window(d: np.ndarray, i: int, reach: float):
    """Indices on each side of the closest approach i where the shot is
    `reach` away (or the ends of the path)."""
    lo = i
    while lo > 0 and d[lo] < reach:
        lo -= 1
    hi = i
    while hi < len(d) - 1 and d[hi] < reach:
        hi += 1
    return lo, hi


def _crosses(rs: np.ndarray, A: np.ndarray, B: np.ndarray) -> Optional[int]:
    """First step where the path crosses the moving segment A(t)-B(t)."""
    ab = B - A
    rel = rs - A
    side = ab[:, 0] * rel[:, 1] - ab[:, 1] * rel[:, 0]
    s = np.einsum("kj,kj->k", rel, ab) / np.maximum(np.einsum("kj,kj->k", ab, ab), 1e-30)
    flips = np.flatnonzero((np.sign(side[:-1]) * np.sign(side[1:]) < 0)
                           & (s[:-1] > 0) & (s[:-1] < 1) & (s[1:] > 0) & (s[1:] < 1))
    return int(flips[0]) + 1 if flips.size else None


def find_tricks(pred: Prediction, eph: Ephemeris, target: int) -> List[Trick]:
    ts, rs, vs = pred.path()
    t_end = pred.t_out
    sel = ts <= t_end + 1.0
    ts, rs, vs = ts[sel], rs[sel], vs[sel]
    if len(ts) < 3:
        return []
    out: List[Trick] = []
    P, V = eph.state(ts)
    hits_target = pred.kind == "hit" and pred.hit_body == target

    # ---- obstacles --------------------------------------------------------
    fld = getattr(eph, "obstacles", None)
    if fld is not None and fld.n and eph.alive[fld.target]:
        H = hitbox_radius(eph.radius[fld.target], fld.target)
        O = fld.positions_many(P, ts)                       # (n, m, 2)
        vrel = vs - V[:, fld.target]                         # obstacles ride with the target
        swallowed_by = pred.obstacle if pred.kind == "swallowed" else -1
        groups_done = set()
        for j, o in enumerate(fld.items):
            d = np.hypot(*(rs - O[:, j]).T)
            i = int(np.argmin(d))
            if i == 0 or i == len(d) - 1 or j == swallowed_by:
                continue                                     # no real pass, or it died there
            dmin = float(d[i])
            if o.gm > 0 and dmin < 2.5 * H:
                lo, hi = _window(d, i, max(3.0 * dmin, 0.8 * H))
                bend = _angle(vrel[lo], vrel[hi])
                if bend > 110:
                    out.append(Trick(ts[i], "hairpin", "HAIRPIN!", int(250 + 3 * bend), rs[i].copy()))
                elif bend > 35:
                    out.append(Trick(ts[i], "slingshot", "SLINGSHOT!", int(100 + 4 * bend), rs[i].copy()))
            if o.core > 0 and dmin < 2.4 * o.core:
                out.append(Trick(ts[i], "close", "CLOSE CALL!", 175, rs[i].copy()))
            if o.kind == "sentinel" and dmin < 1.0 * H:
                out.append(Trick(ts[i], "dodge", "SENTINEL DODGE!", 150, rs[i].copy()))
            if o.gm < 0 and hits_target and dmin < 2.0 * H:
                lo, hi = _window(d, i, max(3.0 * dmin, 1.2 * H))
                bend = _angle(vrel[lo], vrel[hi])
                if bend > 20:
                    out.append(Trick(ts[i], "bank", "BANK SHOT!", int(150 + 3 * bend), rs[i].copy()))
        # Between the twins / between two neighbouring mines.
        for j, o in enumerate(fld.items):
            for k in range(j + 1, fld.n):
                q = fld.items[k]
                if o.kind == "twin" and q.kind == "twin" and (o.cx, o.cy) == (q.cx, q.cy):
                    kind, label, pts = "needle", "THREAD THE NEEDLE!", 300
                elif (o.kind == "mine" and q.kind == "mine" and k == j + 1
                      and math.hypot(o.cx - q.cx, o.cy - q.cy) < 1.5 * H):
                    kind, label, pts = "mines", "MINEFIELD RUN!", 200
                else:
                    continue
                if (kind, o.cx if kind == "needle" else 0) in groups_done:
                    continue
                c = _crosses(rs, O[:, j], O[:, k])
                if c is not None and (swallowed_by < 0 or ts[c] < pred.t_play_end):
                    groups_done.add((kind, o.cx if kind == "needle" else 0))
                    out.append(Trick(ts[c], kind, label, pts, rs[c].copy()))

    # ---- planets bending the shot -----------------------------------------
    t0 = ts[0]
    for b in range(1, N_BODIES):
        if not eph.alive[b] or b == target:
            continue
        m = ts > t0 + 2 * DAY
        if m.sum() < 3:
            break
        d = np.hypot(*(rs[m] - P[m, b]).T)
        i = int(np.argmin(d))
        if i == 0 or i == len(d) - 1:
            continue
        if pred.hit_body == b:
            continue
        v = float(np.hypot(*(vs[m][i] - V[m, b][i])))
        delta = math.degrees(2 * math.asin(1.0 / (1.0 + d[i] * v * v / (G * eph.mass[b]))))
        if delta > 12:
            out.append(Trick(float(ts[m][i]), "assist", f"{BODIES[b].name.upper()} ASSIST!",
                             int(120 + 3 * delta), rs[m][i].copy()))

    # ---- how it struck ------------------------------------------------------
    if hits_target:
        if pred.zone == "direct":
            out.append(Trick(pred.t_hit, "direct", "DIRECT HIT!", 200, rs[-1].copy()))
        elif pred.zone == "bullseye":
            out.append(Trick(pred.t_hit, "bullseye", "BULLSEYE!", 100, rs[-1].copy()))
    out.sort(key=lambda tr: tr.t)
    return out
