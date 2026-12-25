"""Endless mode: sector after sector, each target guarded by obstacles.

The solar system is the real one every time.  What changes is the gravity
around the target: dark stars, repulsors, sentinels, twin stars and mine
fields that act on the SHOT only (see Obstacle / ObstacleField in physics.py)
- the planets never feel them.

Each sector is built from the run's seed:
  1. Pick a target (the pool grows with the sector number).
  2. Fly the targeting computer's own shot with no obstacles: that gives the
     natural approach direction and arrival speed v.
  3. Block that natural approach (so the obvious shot does not work), then
     scatter more obstacles around.  Strengths are set from v and the hitbox
     size H, so a pass at ~2 H bends the shot by a chosen angle whatever the
     planet:  deflection ~ 2 GM / (b v^2)  ->  GM = theta H v^2.
  4. Prove it can still be done: the targeting computer must find a shot
     through the obstacles; if not, they are weakened and tried again.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from dataclasses import dataclass, field, replace

import numpy as np

from physics import (
    BODIES,
    EPOCH_T,
    Ephemeris,
    MOON,
    Obstacle,
    ObstacleField,
    OBSTACLE_INFO,
    Planner,
    ShotParams,
    hitbox_radius,
)
from levels import LEVELS, MASS_RANGE, Level


# Which kind of obstacle first shows up in which sector.
UNLOCK = {"well": 1, "repulsor": 2, "sentinel": 3, "mine": 5, "twin": 7}
# Targets in the order they join the pool (easier ones first).
TARGET_ORDER = list(range(len(LEVELS)))             # indices into LEVELS (already easiest first)
VERIFY_SECONDS = 14.0                                # per attempt (Mercury's narrow way in needs ~11 s)
GENERATE_BUDGET = 50.0                               # seconds before a sector is taken as it stands


@dataclass
class Sector:
    n: int
    level: Level
    level_index: int                 # the regular level with the same target
    field: ObstacleField
    new_kinds: List[str] = field(default_factory=list)
    verified: bool = False
    weakened: int = 0                # how many times it had to be softened to be solvable

    @property
    def target(self) -> int:
        return self.level.target

    def kinds(self) -> List[str]:
        seen: List[str] = []
        for o in self.field.items:
            if o.kind not in seen:
                seen.append(o.kind)
        return seen


def sector_seed(run_seed: int, n: int) -> np.random.Generator:
    return np.random.default_rng([int(run_seed) & 0xFFFFFFFF, n])


def unlocked(n: int) -> List[str]:
    return [k for k, s in UNLOCK.items() if n >= s]


def _baseline(eph: Ephemeris, lv: Level, deadline: float):
    """The targeting computer's shot with no obstacles: (approach unit vector
    in the target's frame, arrival speed), or None."""
    pl = Planner(eph, lv.target, ShotParams(EPOCH_T, 0.0, lv.speed, 1e18), lv.horizon, MASS_RANGE,
                 set_mass=False)
    while not pl.advance(0.25):
        if time.perf_counter() > deadline:
            return None
    p = pl.prediction
    if not (pl.success and p is not None and p.kind == "hit"):
        return None
    T = lv.target
    parent = max(0, BODIES[T].parent)
    ts, rs, _ = p.path()
    P = eph.positions(ts)
    rel = rs - P[:, T]
    H = hitbox_radius(eph.radius[T], T)
    d = np.hypot(*rel.T)
    far = np.flatnonzero(d > 3.0 * H)
    k = int(far[-1]) if far.size else 0
    u = P[k, T] - P[k, parent]
    u = u / (np.hypot(*u) or 1.0)
    w = rel[k] / (d[k] or 1.0)                                # where it comes from, world frame
    local = np.array([w[0] * u[0] + w[1] * u[1], -w[0] * u[1] + w[1] * u[0]])
    return local / (np.hypot(*local) or 1.0), max(p.v_entry, 500.0)

CORE_SCALE = 0.6
def _build(n: int, rng: np.random.Generator, T: int, H: float, v: float, a_par: float,
           approach: np.ndarray, strength: float) -> List[Obstacle]:
    """Lay out the obstacles of sector n (all distances in the target's frame)."""
    theta =min(1.2, 0.45 + 0.07 * n) * strength      # bend at ~2 H, radians (40 deg+ from sector 1)
    gm0 = theta * H * v * v
    t_cross = H / v
    r_max = max(2.6 * H, min(8.0 * H, 0.55 * a_par))
    parent_at = np.array([-a_par, 0.0])
    items: List[Obstacle] = []
    spots: List[Tuple[np.ndarray, float]] = []          # (centre, keep-out radius)

    def free(c: np.ndarray, keep: float) -> bool:
        if np.hypot(*c) < 2.5 * H + keep:
            return False
        if T == MOON and np.hypot(*(c - parent_at)) < 0.9 * H + keep:
            return False                                 # keep Earth (the launch pad) clear
        return all(np.hypot(*(c - s)) > keep + k + 0.5 * H for s, k in spots)

    def place(keep: float, near: Optional[np.ndarray] = None, tries: int = 60) -> Optional[np.ndarray]:
        for i in range(tries):
            if near is not None and i < tries // 2:
                ang = math.atan2(near[1], near[0]) + rng.normal(0, 0.25)
                d = rng.uniform(3.0, 4.2) * H + keep
            else:
                ang = rng.uniform(-math.pi, math.pi)
                d = rng.uniform(2.2 * H + keep, max(2.3 * H + keep, r_max))
            c = np.array([math.cos(ang), math.sin(ang)]) * d
            if free(c, keep):
                spots.append((c, keep))
                return c
        return None

    def add(kind: str, near: Optional[np.ndarray] = None) -> None:
        spin = rng.choice([-1.0, 1.0])
        if kind == "well":
            core = rng.uniform(0.12, 0.2) * H
            c = place(core + 0.3 * H, near)
            if c is not None:
                items.append(Obstacle("well", c[0], c[1], gm0 * rng.uniform(0.9, 1.4), core=core,
                                      soft=0.05 * H))
        elif kind == "repulsor":
            c = place(0.6 * H, near)
            if c is not None:
                items.append(Obstacle("repulsor", c[0], c[1], -1.8 * gm0 * rng.uniform(0.85, 1.2),
                                      soft=0.4 * H))
        elif kind == "sentinel":
            core = 0.14 * H
            rad = rng.uniform(2.2, 3.0) * H
            period = rng.uniform(5.0, 10.0) * t_cross
            items.append(Obstacle("sentinel", 0.0, 0.0, 0.9 * gm0, core=core, soft=0.05 * H, radius=rad,
                                  omega=spin * 2 * math.pi / period, phase=rng.uniform(0, 2 * math.pi)))
        elif kind == "twin":
            rad = 0.75 * H
            c = place(rad + 0.4 * H, near)
            if c is not None:
                om = spin * 2 * math.pi / (rng.uniform(3.0, 5.0) * t_cross)
                ph = rng.uniform(0, 2 * math.pi)
                for k in range(2):
                    items.append(Obstacle("twin", c[0], c[1], 0.7 * gm0, core=0.12 * H, soft=0.05 * H,
                                          radius=rad, omega=om, phase=ph + k * math.pi))
        elif kind == "mine":
            # A curved line of mines across the way in.
            base = near if near is not None else np.array([-1.0, 0.0])
            ang0 = math.atan2(base[1], base[0]) + rng.normal(0, 0.3)
            d = rng.uniform(2.6, 3.2) * H
            count = int(rng.integers(4, 7))
            step = 0.95 * H / d
            for k in range(count):
                ang = ang0 + (k - (count - 1) / 2) * step
                c = np.array([math.cos(ang), math.sin(ang)]) * d
                if free(c, 0.15 * H):
                    spots.append((c, 0.15 * H))
                    items.append(Obstacle("mine", c[0], c[1], 0.32 * gm0, core=0.11 * H, soft=0.03 * H))

    # 1. Block the natural approach.
    pool = unlocked(n)
    blockers = [k for k in ("well", "mine", "twin") if k in pool]
    first = blockers[-1] if n == UNLOCK.get(blockers[-1], 0) else str(rng.choice(blockers))
    add(first, near=approach)
    # 2. The sector's other obstacles: something new gets shown off first.
    extra = min(3, (n - 1) // 2)
    new = [k for k, s in UNLOCK.items() if s == n and k != first]
    picks = new + [str(rng.choice(pool)) for _ in range(extra - len(new))]
    for kind in picks:
        if kind == "sentinel" and any(o.kind == "sentinel" for o in items):
            kind = "well"
        add(kind, near=approach if rng.random() < 0.35 else None)
    return [replace(o, core=o.core * CORE_SCALE) for o in items]


def generate_sector(n: int, run_seed: int, max_attempts: int = 3) -> Sector:
    rng = sector_seed(run_seed, n)
    pool = TARGET_ORDER[:min(len(TARGET_ORDER), 2 + (n + 1) // 2)]
    li = int(rng.choice(pool))
    base = LEVELS[li]
    T = base.target
    lv = Level(T, f"Sector {n}", base.speed, base.horizon * 1.25, base.stars)
    eph = Ephemeris()
    H = hitbox_radius(eph.radius[T], T)
    P = eph.positions(EPOCH_T)
    a_par = float(np.hypot(*(P[T] - P[max(0, BODIES[T].parent)])))
    start = time.perf_counter()
    found = _baseline(eph, lv, start + 10.0)
    approach, v = found if found is not None else (np.array([-1.0, 0.0]), 0.4 * base.speed)
    new_kinds = [k for k, s in UNLOCK.items() if s == n]
    layout_seed = int(rng.integers(1 << 30))
    strength = 1.0
    sector = None
    for attempt in range(max_attempts):
        items = _build(n, np.random.default_rng(layout_seed), T, H, v, a_par, approach, strength)
        fld = ObstacleField(T, items, EPOCH_T, v_ref=v, h_ref=H)
        sector = Sector(n, lv, li, fld, new_kinds, False, attempt)
        eph.obstacles = fld
        if verify(eph, lv):
            sector.verified = True
            break
        strength *= 0.7
    if sector is not None and not sector.verified:
        # Last resort: weakening only lowers the pull - the cores that swallow
        # stay the same size and can still plug a narrow way in (Mercury).
        # Clear the natural approach, the nearest obstacle first.
        aim = approach * 2.8 * H
        left = sorted(sector.field.items, key=lambda o: math.hypot(o.cx - aim[0], o.cy - aim[1]))
        for k in range(4):
            left = left[1:]
            if not left or time.perf_counter() - start > GENERATE_BUDGET:
                break
            fld = ObstacleField(T, left, EPOCH_T, v_ref=v, h_ref=H)
            eph.obstacles = fld
            ok = verify(eph, lv)
            # Unproven or not, the thinned-out field is the fairer one to play.
            sector = Sector(n, lv, li, fld, new_kinds, ok, max_attempts + k)
            if ok:
                break
    eph.obstacles = None
    return sector


def verify(eph: Ephemeris, lv: Level, seconds: float = VERIFY_SECONDS) -> bool:
    """Can the targeting computer still hit the target from Earth?"""
    pl = Planner(eph, lv.target, ShotParams(EPOCH_T, 0.0, lv.speed, 1e18), lv.horizon, MASS_RANGE,
                 set_mass=False)
    deadline = time.perf_counter() + seconds
    while not pl.advance(0.25):
        if time.perf_counter() > deadline:
            return False
    p = pl.prediction
    return bool(pl.success and p is not None and p.kind == "hit")


def describe(kind: str) -> Tuple[str, str]:
    return OBSTACLE_INFO[kind]


# =============================================================================
# A run: sectors one after another, the next one built in the background
# =============================================================================

class EndlessRun:
    """One endless run.  Sector n+1 is generated on a background thread
    while you play sector n, so there is no wait between sectors."""

    def __init__(self, seed: Optional[int] = None):
        self.seed = int(seed) if seed is not None else int(np.random.SeedSequence().entropy % (1 << 31))
        self.n = 1                      # the sector being played
        self.cleared = 0                # sectors broken so far
        self.total = 0                  # points so far
        self.scores: List[int] = []
        self.combo = 0                  # tricky hits / one-shot clears in a row; a miss resets it
        self.best_combo = 0
        self.best_before: Optional[dict] = None     # the saved best when this run began
        self._sectors: dict = {}
        self._threads: dict = {}
        self._lock = threading.Lock()
        self.error: Optional[BaseException] = None

    def prepare(self, n: int) -> None:
        with self._lock:
            if n in self._sectors or n in self._threads:
                return
            th = threading.Thread(target=self._generate, args=(n,), daemon=True,
                                  name=f"sector-{n}")
            self._threads[n] = th
        th.start()

    def _generate(self, n: int) -> None:
        try:
            s = generate_sector(n, self.seed)
            with self._lock:
                self._sectors[n] = s
        except BaseException as exc:          # shown on the loading screen
            self.error = exc

    def ready(self, n: Optional[int] = None) -> Optional[Sector]:
        with self._lock:
            return self._sectors.get(self.n if n is None else n)

    @property
    def current(self) -> Optional[Sector]:
        return self.ready(self.n)

    @property
    def mult(self) -> float:
        """Score multiplier from the combo: x1, x2, x3 ... up to x8."""
        return float(1 + min(7, self.combo))

    def won(self, score: int) -> None:
        """Sector n broken: bank the points (call once per sector)."""
        if self.cleared >= self.n:
            return
        self.cleared = self.n
        self.total += int(score)
        self.scores.append(int(score))

    def next(self) -> None:
        with self._lock:
            for k in [k for k in self._sectors if k < self.n]:
                del self._sectors[k]
        self.n += 1
