#!/usr/bin/env python3
r"""
gravity_billiards.py - GRAVITY BILLIARDS: an endless physics game
==================================================================

    py gravity_billiards.py                  play
    py gravity_billiards.py --seed 42        replay the same run of star systems
    py gravity_billiards.py --selftest       check the game's physics without a window

Needs solar_system.py in the same folder (it provides the physics engine),
plus pygame and numpy.  numba is optional but makes everything faster.


THE IDEA
--------
Every wave you get a new, randomly generated star system: a star, one or
two inhabited WORLDS you must protect, some GIANT planets, two or three
small rocky PLANETS (unprotected - obstacles, slingshots and pockets), and
DEBRIS - grey rocks and blue comets - that you must clear.  You clear debris by
firing objects into the system from its edge.

Nothing bounces.  Your shot moves debris with its GRAVITY as it flies
past, exactly like a real star or planet would.  Everything follows true
Newtonian N-body physics (solar_system.py, sections 1-2 and 11); nothing
is faked or scaled.  Everything is drawn on a logarithmic distance scale
(solar_system.py section 8), so the whole system fits on screen.

A piece of debris is CLEARED when it:
    EJECTED      leaves the system on an escape trajectory         300
    SUNK         falls into the star                                400
    POCKETED     crashes into a giant planet                        300
    CRASHED      crashes into a small rocky planet                  150
    DIRECT HIT   collides with your shot                            250
    LOST         drifts out past twice the edge (still bound)       100
Direct hits are possible in the small early systems if you line them up
with the preview, but they test aim, not physics, so they pay less.

The physics you need (this is how you score well):

  * A flyby gives a kick of roughly  dv ~ 2 G M / (b v)
      M = your shot's mass, b = how close it passes, v = relative speed.
    Pass CLOSE and pass SLOW.  Faster shots kick LESS - they don't stay
    near long enough.  Flying ALONG with a rock (the same way round the
    star) keeps the relative speed low.
  * Direction matters.  If your shot passes IN FRONT of a moving rock, it
    pulls the rock forward: faster, bigger orbit, out it goes.  Passing
    BEHIND pulls it backward: slower, it falls toward the star.
  * Escaping needs a rock's orbital energy raised to zero.  Comets on
    stretched orbits are already close to that, so a small kick when they
    swing past the star throws them out.  Rocks on round orbits need much
    bigger kicks.
  * Heavy shots kick everything harder - including your worlds.  Use the
    lightest shot that will do the job: light shots score more.
  * Giants are your pockets: nudge a rock onto a path that crosses a
    giant's and the giant may swallow it or fling it out for you.

THE SHOTS (a tray of 3 random ones; use all 3 to get a new tray)
-------------------------------------------------------------------
    Ice Giant    light and fast, small kicks          score x3
    Gas Giant    all-rounder                          score x2
    Splitter     SPACE in flight splits it in three   score x2
    Thruster     SPACE: speed-up burn,                score x2
                 SHIFT+SPACE: braking burn
    Brown Dwarf  heavy: big kicks, big risk           score x1
    White Dwarf  rare: a dead star (0.6 Suns)         score x0.5
                 that wrecks everything near it

Masses are fractions of the system's star (shown on each card), so the
game feels the same around a small red dwarf or a big white star.  The
names are honest: a real comet or moon has far too little gravity to move
anything, so the "light" shot is an ice giant, not a comet.  The slowest
possible launch is just above the escape speed at the edge; anything
slower would be trapped from the start.  A shot that still ends up
trapped (by losing energy to a planet, or by braking) stays in the
system as debris - true physics: it doesn't vanish.

TURNS AND TIME
--------------
Time runs at ONE steady pace all the time - while you aim and while your
shot flies - so the planets never jump between slow and fast.  At normal
pace, 1.2 years of the outermost planet pass every 8 seconds.  , and .
change the pace (x0.25 .. x2), hold F to fast-forward, T freezes time
while you aim.

A turn ends as soon as your shot is gone (it left the system or crashed)
and every rock it gave escape energy has left; then you aim the next one
while everything keeps moving.  Whatever your shot set in motion keeps
happening - and anything cleared within one turn length of its launch
still counts for it, with its multiplier and combo.  A shot still in the
system after a full turn length (1.2 outer-planet years) is trapped and
becomes debris.  Debris that clears itself outside any shot's window
scores base points only; it can also hit a world while you think - true
physics doesn't wait.

PROTECTED WORLDS
----------------
Each inhabited world has 100 health.  It loses health when:
    * something crashes into it (debris: -35 health and -200 points), or
    * its orbit is pushed off course.  Its original orbit is drawn as a
      dashed green ring.  At the end of each turn the orbit is compared
      with the original: changing the orbit's size by more than 1%, or its
      stretch (eccentricity) beyond its natural wobble, costs health,
      reaching 0 at a 10% size change.  Damage is permanent.
Each health point lost costs 5 points.  A world at 0 health, destroyed, or
flung out of its system ends the game.

ENDLESS PRESSURE (the Block Blast part)
---------------------------------------
After every tray of 3 shots, comets fall in from the edge: one every other
tray in wave 1, then one per tray, +1 every three waves.  If 12 pieces of
debris pile up, the system is OVERRUN and the game is over.  Clear every
piece of debris and the system is CLEAN: bonus points (500 x wave), and you
jump to the next, harder star system.

Score multipliers:
    shot type   x0.5 .. x3 (above)
    combo       the 2nd clear in one turn scores x2, the 3rd x3, ...
    streak      +25% for every turn in a row that cleared something
Extra points:
    KICK              a rock pushed at least 20% of the way to escaping,
                      but not cleared: up to 40 x shot multiplier
    GRAVITY ASSIST    your shot leaves the system faster than it came in,
                      having stolen energy from a planet's motion
Costs:
    discarding a card -50, world damage -5 per health point,
    debris hitting a world -200

Waves get harder: more worlds, giants and debris, more comets per tray,
and the aim preview covers less of the turn (all of it in waves 1-2, then
8% less per wave, down to 35%).


CONTROLS
--------
    1 / 2 / 3, click a card      choose a shot from the tray
    right-click a card           discard it (-50 points)
    click near the edge ring     place the shot on the ring at that angle
      ...and drag                aim: direction, and length = speed
    release                      the aim stays; fine-tune it, then fire:
    LEFT / RIGHT, mouse wheel    rotate the aim (hold SHIFT: 10x finer)
    UP / DOWN                    speed up / down (SHIFT: finer)
    A / D                        slide the launch point along the ring
    SPACE or ENTER               FIRE
    right-click                  clear the aim
    T                            freeze / resume time while aiming
    , / .                        slower / faster pace (always)
    mouse wheel (no aim)         zoom the log view's inner scale
  In flight:
    SPACE                        the shot's ability (split / burn)
    SHIFT + SPACE                Thruster: braking burn
    hold F                       fast-forward
  Any time:
    P                            pause
    H                            help
    Esc                          quit (Enter restarts after game over)


THE AIM PREVIEW IS THE REAL FUTURE
----------------------------------
While you aim, the game copies the whole system, adds your shot and runs
the real simulation ahead - the very same physics, step sizes and escape
checks that the turn will use - so the dashed line is exactly where the
shot will go (until you use an ability).  The self-test checks this bit
for bit.  For each rock and world the shot affects, a ghost marks where
that body is at the closest approach, labelled with what the simulation
says will have happened by the end of the preview:

    +62% to escape     the rock's orbital energy was raised 62% of the way
                       from where it was to zero (= escaping)
    slowed 20%         it lost energy: pushed inward, toward the star
    EJECTED! / SUNK! / POCKETED! / DIRECT HIT!
    -12 health         a world's orbit will be pushed off course
    DESTROYED!  GAME OVER

From wave 3 the preview covers a shrinking part of the turn, so you need
the physics above to judge what happens after it ends.

Exact even though time keeps flowing: the preview is computed from a
LAUNCH MOMENT a fraction of a second ahead (a copy of the system run
forward to one of its own step boundaries).  When you fire, the system
runs on to that exact moment and the shot launches there - typically
within a quarter of a second with numba ("Launching...").  As the planets
move on, the preview is rebuilt from the next launch moment, so the line
follows them.  See Game.launch_base and GameApp._update_preview.


THE STAR SYSTEM GENERATOR (generate_level, validate_level)
----------------------------------------------------------
1. A star of 0.35 - 1.6 Suns (radius and colour from its mass).
2. 4 - 8 planets (1-2 worlds, 1-3 giants, 2-3 small rocky planets) on
   nearly circular orbits, spaced outward by 1.28 - 1.6x, and pushed
   further apart until neighbours are at least 8 "mutual Hill radii"
   apart - the separation planetary scientists use as a rule of thumb for
   stability.  Giants scale with the star's mass.  If the outermost orbit
   comes out more than 16x the innermost, the layout is drawn again: that
   keeps the number of physics steps per turn modest.
3. Debris (2 + wave rocks, up to 8) in the gaps between planets and
   beyond the last one, clear of every planet's Hill sphere; comets on
   stretched orbits from wave 2.
4. The edge of the table is 2.2x the furthest orbit.
5. The time step is 1/200 of the shortest planet or rock period (leapfrog
   with adaptive sub-steps for close passes; solar_system.py sections 2,
   11).
6. VALIDATION: the system is simulated for two turns with no shots (with
   3x coarser steps, to be quick).  It's rejected if any planet collides
   or escapes, a world's orbit drifts, or more than one rock clears itself.
   Each world's natural eccentricity wobble is measured and becomes its
   tolerance, so you are never punished for the system's own behaviour.
   World orbits are measured around the centre of mass of the star and
   every planet inside them (Jacobi coordinates), because giants swing the
   star around and would otherwise fake a wobble (World.orbit_of).


CODE MAP
--------
    constants, ShotType, SHOT_TYPES ....... tuning knobs and the shot table
    Body .................................. a body's game identity
    Level, generate_level, validate_level,
    make_level ............................ the star system generator
    World ................................. live physics + body bookkeeping
                                            (stepping, merges, escapes,
                                            history for trails/preview)
    orbital_energy, escape_progress,
    orbit_damage .......................... measuring outcomes
    Preview ............................... the exact aim preview
    Game .................................. the rules: tray, turns, scoring,
                                            worlds, debris, waves
    GameApp (bottom) ...................... the pygame front end
    run_selftest .......................... headless checks
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import solar_system as ss
except ImportError:  # pragma: no cover
    print("gravity_billiards.py needs solar_system.py in the same folder.")
    raise

from solar_system import (AU, DAY, G, M_EARTH, M_JUPITER, M_SUN, YEAR, FAST,
                          NBodySystem, elements_to_state, init_fast_physics)

pygame = ss.pygame


# =============================================================================
# Tuning knobs
# =============================================================================

R_SUN = 6.957e8
R_JUPITER = 6.9911e7

EDGE_FACTOR = 2.2                 # table edge = this x the furthest orbit
STEPS_PER_INNER_ORBIT = 200       # time step = shortest period / this
MAX_ORBIT_RATIO = 16.0            # outermost / innermost planet orbit (keeps
                                  # the number of steps per turn reasonable)
HILL_SPACING = 8.0                # neighbouring planets >= this many mutual
                                  # Hill radii apart
VALIDATE_TURNS = 2.0              # validation: simulate this many turns...
VALIDATE_DT_FACTOR = 3.0          # ...with steps this much coarser
TURN_OUTER_PERIODS = 1.2          # a turn lasts at most this many outer-planet years
TURN_REAL_SECONDS = 8.0           # ...which take this long at normal pace
TURN_ESCAPE_EXTENSION = 2.5       # a turn runs up to this x longer while rocks
                                  # that already have escape energy are leaving
CHECKS_PER_TURN = 150             # escape checks per turn length
LAUNCH_RADIUS = 0.995             # shots start just inside the edge ring

DEBRIS_CAP = 12                   # this much debris = overrun = game over
TRAY_SIZE = 3
DISCARD_COST = 50

POINTS = {"EJECTED": 300, "SUNK": 400, "POCKETED": 300, "CRASHED": 150,
          "DIRECT HIT": 250, "LOST": 100}
STREAK_BONUS = 0.25               # +25% per consecutive clearing turn...
STREAK_MAX = 8                    # ...up to this many
KICK_POINTS = 40                  # x (kick / kick needed to eject), if >= 20%
ASSIST_POINTS_PER_KMS = 10
WORLD_HIT_POINTS = -200
WORLD_HIT_DAMAGE = 35
HEALTH_POINT_COST = 5
WAVE_CLEAR_BONUS = 500            # x wave number

# World orbit damage: health 0 when the orbit's size changes by this much...
ORBIT_DRIFT_FREE = 0.01           # (changes below this are free)
ORBIT_DRIFT_FATAL = 0.10
ECC_DRIFT_FATAL = 0.15            # ...or eccentricity grows this far past tolerance

PACE_CHOICES = [0.25, 0.5, 1.0, 2.0]  # one pace for everything (, and . keys)
LAUNCH_LEAD_MIN = 0.12            # the aim preview starts this far ahead [real s]
LAUNCH_LEAD_MAX = 6.0             # (grows if the preview takes longer to compute)

FAST_FORWARD_FACTOR = 4.0         # hold F

HISTORY_CAPACITY = 2048

BEST_SCORE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "gravity_billiards_best.json")


# =============================================================================
# The shots
# =============================================================================

@dataclass(frozen=True)
class ShotType:
    """One kind of shot in the tray.

    mass_frac:   mass as a fraction of the system's star (or None)
    mass_abs:    absolute mass in kg (used instead when set)
    density:     kg/m^3, gives the radius (only matters for collisions)
    speeds:      (unused, fastest) launch speed, in units of the outer
                 planet's orbital speed - so they suit any system's scale.
                 The slowest launch is always just above the escape speed
                 at the edge (see Game.speed_range).
    mult:        score multiplier
    ability:     None, "split" or "burn"
    weight:      how often it appears in the tray
    """
    key: str
    name: str
    mass_frac: Optional[float]
    mass_abs: Optional[float]
    density: float
    speeds: Tuple[float, float]
    mult: float
    ability: Optional[str]
    color: Tuple[int, int, int]
    blurb: str
    weight: float

    def mass(self, star_mass: float) -> float:
        return self.mass_abs if self.mass_abs is not None else self.mass_frac * star_mass

    def radius(self, mass: float) -> float:
        return (3.0 * mass / (4.0 * math.pi * self.density)) ** (1.0 / 3.0)


SHOT_TYPES: Dict[str, ShotType] = {s.key: s for s in [
    ShotType("ice", "Ice Giant", 3e-4, None, 1600.0, (0.0, 5.0), 3.0, None,
             (140, 215, 255), "Light & fast. Small kicks.", 28),
    ShotType("gas", "Gas Giant", 2e-3, None, 1300.0, (0.0, 4.0), 2.0, None,
             (232, 182, 122), "The all-rounder.", 28),
    ShotType("split", "Splitter", 3e-3, None, 1300.0, (0.0, 4.0), 2.0, "split",
             (255, 130, 205), "SPACE in flight: split in 3.", 15),
    ShotType("burn", "Thruster", 2e-3, None, 1300.0, (0.0, 4.0), 2.0, "burn",
             (140, 255, 160), "SPACE: burn. SHIFT+SPACE: brake.", 15),
    ShotType("brown", "Brown Dwarf", 1.3e-2, None, 20000.0, (0.0, 2.5), 1.0, None,
             (205, 95, 70), "Heavy. Big kicks, big risk.", 10),
    ShotType("white", "White Dwarf", None, 0.6 * M_SUN, 4.3e8, (0.0, 2.0), 0.5, None,
             (235, 240, 255), "A dead star. Wrecks everything.", 2.5),
]}

SPLIT_SPREAD = 0.2       # splitter pieces fly apart at 20% of the shot's speed
BURN_FRACTION = 0.35     # thruster burn changes speed by 35%


# =============================================================================
# Bodies
# =============================================================================

@dataclass(eq=False)
class Body:
    """A body's identity in the game.  (Mass, position and velocity live in
    the physics engine's arrays; World keeps this list in the same order.)

    kind: "star", "world" (protected), "giant", "planet" (small rocky,
    unprotected), "debris" or "shot".
    Compared by identity, so a Body stays "the same rock" when other
    bodies are added or removed around it.
    """
    name: str
    kind: str
    color: Tuple[int, int, int]
    radius: float
    sub: str = ""                       # debris: "rock", "comet", "stray"
    shot: Optional[ShotType] = None
    # Protected worlds: the reference orbit and damage so far.
    a0: float = 0.0
    e0: float = 0.0
    varpi0: float = 0.0
    e_tol: float = 0.03
    impact_damage: float = 0.0
    orbit_damage: float = 0.0
    # Shots
    v_inf_in: float = 0.0               # speed it would have far away, at launch
    ability_used: bool = False
    # Trails (positions relative to the star)
    trail_dt: float = math.inf
    trail_last: Optional[float] = None
    trail: deque = field(default_factory=lambda: deque(maxlen=300))

    @property
    def health(self) -> float:
        return max(0.0, 100.0 - self.impact_damage - self.orbit_damage)


def star_color(mass_suns: float) -> Tuple[int, int, int]:
    """Rough colour of a main-sequence star of this mass."""
    if mass_suns < 0.5:
        return (255, 140, 95)       # red dwarf
    if mass_suns < 0.8:
        return (255, 180, 115)      # orange dwarf
    if mass_suns < 1.1:
        return (255, 222, 140)      # sun-like
    if mass_suns < 1.4:
        return (255, 242, 210)      # yellow-white
    return (215, 228, 255)          # white


STAR_NAMES = ["Kepler", "Gliese", "Ross", "Wolf", "Luyten", "Lacaille", "TOI", "WASP",
              "HD", "Tau", "Kapteyn", "Struve", "Barnard", "Teegarden", "Proxima", "Lalande"]
WORLD_COLORS = [(90, 170, 255), (80, 210, 170), (120, 200, 255), (100, 230, 140)]
ROCKY_COLORS = [(176, 150, 130), (200, 120, 90), (150, 145, 140), (190, 170, 120),
                (160, 120, 110)]
GIANT_COLORS = [(232, 190, 140), (215, 160, 105), (150, 200, 210), (200, 170, 220),
                (225, 205, 150)]


# =============================================================================
# The star system generator
# =============================================================================

@dataclass
class Level:
    """A generated star system, ready to play."""
    seed: int
    wave: int
    name: str
    bodies: List[Body]
    m: np.ndarray
    pos: np.ndarray
    vel: np.ndarray
    R: np.ndarray
    star_mass: float
    a_in: float               # innermost planet orbit [m]
    a_out: float              # outermost planet orbit [m]
    edge: float               # radius of the table edge [m]
    dt: float                 # physics time step [s]
    turn_length: float        # longest turn, simulated seconds
    v_unit: float             # orbital speed at a_out [m/s] (shot speed unit)
    preview_fraction: float   # how much of the flight the aim preview covers
    attempts: int = 1


def _hill_radius(a: float, m: float, star: float) -> float:
    return a * (m / (3.0 * star)) ** (1.0 / 3.0)


def _period(a: float, mu: float) -> float:
    return 2.0 * math.pi * math.sqrt(a ** 3 / mu)


def comets_per_tray(wave: int, trays_done: int) -> int:
    """How many comets fall in after a tray is used up.

    Wave 1 eases you in with one every other tray; from wave 2 it's
    1 per tray, +1 every three waves, up to 4.
    """
    if wave == 1:
        return trays_done % 2
    return min(4, 1 + (wave - 2) // 3)


def preview_fraction_for(wave: int) -> float:
    """The aim preview covers the whole flight in waves 1-2, then less."""
    return 1.0 if wave <= 2 else max(0.35, 1.0 - 0.08 * (wave - 2))


def generate_level(wave: int, rng: random.Random) -> Level:
    """Build one random star system for this wave (not yet validated)."""
    seed = rng.randrange(1 << 30)
    r = random.Random(seed)
    star_suns = r.uniform(0.35, 1.6)
    M = star_suns * M_SUN
    name = f"{r.choice(STAR_NAMES)}-{r.randrange(10, 9999)}"

    n_world = 1 if wave < 3 else 2
    n_giant = 1 + (wave >= 2) + (wave >= 5)
    n_rocky = 2 + (wave >= 3)
    roles = ["world"] * n_world + ["giant"] * n_giant + ["planet"] * n_rocky
    letters = "bcdefghijk"

    def planet_mass(kind: str) -> float:
        if kind == "world":
            return r.uniform(0.5, 4.0) * M_EARTH
        if kind == "planet":
            return r.uniform(0.05, 0.6) * M_EARTH            # Mercury..Mars-like
        # Giants scale with the star, so a small star gets smaller giants.
        return math.exp(r.uniform(math.log(0.15), math.log(1.5))) * M_JUPITER * star_suns

    # Orbits spaced for stability; if the system comes out too spread out
    # (too many physics steps per turn), draw it again.
    for _ in range(200):
        r.shuffle(roles)
        masses = [planet_mass(k) for k in roles]
        a_list = [r.uniform(0.05, 0.10) * AU * math.sqrt(star_suns)]
        for k in range(1, len(roles)):
            a_next = a_list[-1] * r.uniform(1.28, 1.6)
            # Push apart until HILL_SPACING mutual Hill radii separate neighbours.
            while True:
                r_hill = (((masses[k] + masses[k - 1]) / (3 * M)) ** (1 / 3)
                          * 0.5 * (a_next + a_list[-1]))
                if a_next - a_list[-1] >= HILL_SPACING * r_hill:
                    break
                a_next *= 1.05
            a_list.append(a_next)
        if a_list[-1] / a_list[0] <= MAX_ORBIT_RATIO:
            break
    a_in, a_out = a_list[0], a_list[-1]

    bodies: List[Body] = [Body(name, "star", star_color(star_suns), R_SUN * star_suns ** 0.8)]
    elems = []        # (a, e, varpi_deg, L_deg, mass) per planet, relative to the star
    for k, (kind, m, a) in enumerate(zip(roles, masses, a_list)):
        e = r.uniform(0.0, 0.05)
        varpi, L = r.uniform(0, 360), r.uniform(0, 360)
        if kind == "world":
            radius = 6.371e6 * (m / M_EARTH) ** 0.27
            color = WORLD_COLORS[k % len(WORLD_COLORS)]
        elif kind == "planet":
            radius = 6.371e6 * (m / M_EARTH) ** 0.27
            color = r.choice(ROCKY_COLORS)
        else:
            radius = R_JUPITER * min(1.05, (m / M_JUPITER) ** 0.05)
            color = r.choice(GIANT_COLORS)
        bodies.append(Body(f"{name} {letters[k]}", kind, color, radius))
        elems.append((a, e, varpi, L, m))

    # Debris: in the gaps between planets and beyond the last one, chosen in
    # proportion to each region's width (in log terms), at least 5 Hill
    # radii (plus 8%) away from every planet's orbit.
    regions = [(a_list[k], a_list[k + 1]) for k in range(len(a_list) - 1)]
    regions.append((a_out, a_out * 1.8))
    planet_hill = [(a, _hill_radius(a, m, M)) for (a, _, _, _, m) in elems]

    def clear_of_planets(a: float) -> bool:
        return all(abs(a - ap) >= 5 * rh + 0.08 * ap for ap, rh in planet_hill)

    weights = [math.log(hi / lo) for lo, hi in regions]
    n_rocks = 2 + min(wave, 6)
    placed = 0
    tries = 0
    while placed < n_rocks and tries < 2000:
        tries += 1
        lo, hi = r.choices(regions, weights)[0]
        a = math.exp(r.uniform(math.log(lo), math.log(hi)))
        if not clear_of_planets(a):
            continue
        e = r.uniform(0.0, 0.12)
        m = 10 ** r.uniform(19, 21)
        radius = (3 * m / (4 * math.pi * 2500.0)) ** (1 / 3)
        bodies.append(Body(f"Rock {placed + 1}", "debris", (170, 165, 155), radius, sub="rock"))
        elems.append((a, e, r.uniform(0, 360), r.uniform(0, 360), m))
        placed += 1
    n_comets = 1 if wave >= 2 else 0

    # Positions and velocities (relative to the star, then barycentric).
    n = len(bodies)
    m_arr = np.zeros(n)
    pos = np.zeros((n, 2))
    vel = np.zeros((n, 2))
    m_arr[0] = M
    for k, (a, e, varpi, L, m) in enumerate(elems, start=1):
        p, v = elements_to_state(a, e, varpi, L, G * (M + m))
        pos[k], vel[k] = p, v
        m_arr[k] = m
    edge = EDGE_FACTOR * max(a * (1 + e) for (a, e, _, _, _) in elems)
    level = Level(
        seed=seed, wave=wave, name=name, bodies=bodies, m=m_arr, pos=pos, vel=vel,
        R=np.array([b.radius for b in bodies]), star_mass=M, a_in=a_in, a_out=a_out,
        edge=edge, dt=0.0, turn_length=0.0, v_unit=math.sqrt(G * M / a_out),
        preview_fraction=preview_fraction_for(wave))
    for _ in range(n_comets):
        add_comet(level, r)
    _finish_level(level)
    return level


def _comet_state(level: Level, rng: random.Random, r_start: float
                 ) -> Tuple[float, np.ndarray, np.ndarray, float]:
    """A comet falling in from distance r_start on a stretched, bound orbit.

    Its closest approach to the star (perihelion) q is somewhere among the
    planets.  The orbit's size follows from  a = (r_start + q) / 2  and its
    speed from the vis-viva equation  v^2 = GM (2/r - 1/a);  the sideways
    part of the speed comes from its angular momentum  h = sqrt(GM a (1-e^2))
    at that distance, the rest points inward.
    Returns (mass, position, velocity relative to the star, radius).
    """
    M = level.star_mass
    q = math.exp(rng.uniform(math.log(level.a_in * 0.8), math.log(level.a_out * 0.9)))
    a = 0.5 * (r_start + q)
    e = (r_start - q) / (r_start + q)
    mu = G * M
    v = math.sqrt(mu * (2 / r_start - 1 / a))
    v_t = math.sqrt(mu * a * (1 - e * e)) / r_start
    v_r = -math.sqrt(max(v * v - v_t * v_t, 0.0))
    ang = rng.uniform(0, 2 * math.pi)
    rhat = np.array([math.cos(ang), math.sin(ang)])
    that = np.array([-rhat[1], rhat[0]]) * (1 if rng.random() < 0.75 else -1)
    m = 10 ** rng.uniform(18, 20)
    radius = (3 * m / (4 * math.pi * 900.0)) ** (1 / 3)
    return m, r_start * rhat, v_r * rhat + v_t * that, radius


def add_comet(level: Level, rng: random.Random) -> None:
    """Add one infalling comet to a level that hasn't started yet."""
    m, p, v, radius = _comet_state(level, rng, 0.9 * level.edge)
    k = sum(1 for b in level.bodies if b.kind == "debris") + 1
    level.bodies.append(Body(f"Comet {k}", "debris", (175, 225, 255), radius, sub="comet"))
    level.m = np.append(level.m, m)
    level.pos = np.vstack([level.pos, p])
    level.vel = np.vstack([level.vel, v])
    level.R = np.append(level.R, radius)


def _finish_level(level: Level) -> None:
    """Barycentric frame, time step, turn length, trail settings."""
    M = level.star_mass
    level.pos = level.pos - (level.m[:, None] * level.pos).sum(0) / level.m.sum()
    level.vel = level.vel - (level.m[:, None] * level.vel).sum(0) / level.m.sum()
    periods = []
    for i, b in enumerate(level.bodies[1:], start=1):
        r = level.pos[i] - level.pos[0]
        v = level.vel[i] - level.vel[0]
        a, e, P = ss.osculating_elements(r, v, G * (M + level.m[i]))
        # Planets and rocks set the time step.  Comets' fast passes close to
        # the star are handled by adaptive sub-steps instead (they're flagged
        # like launched objects), so they don't slow everything down.
        if P is not None and b.sub != "comet":
            periods.append(P)
        b.trail_dt = (P or _period(level.a_out, G * M)) / 120.0
        b.trail = deque(maxlen=130 if b.kind != "debris" else 200)
    level.dt = min(periods) / STEPS_PER_INNER_ORBIT
    level.turn_length = TURN_OUTER_PERIODS * _period(level.a_out, G * M)


def validate_level(level: Level, turns: float = VALIDATE_TURNS) -> Tuple[bool, str]:
    """Simulate the system with no shots; reject it if it misbehaves.

    Uses steps VALIDATE_DT_FACTOR times coarser than the game (it's a sanity
    check, and generation should take a fraction of a second).  Also
    measures each world's natural eccentricity wobble, which becomes its
    tolerance (Body.e_tol).
    """
    fine_dt = level.dt
    level.dt = fine_dt * VALIDATE_DT_FACTOR
    try:
        return _validate(level, turns)
    finally:
        level.dt = fine_dt


def _validate(level: Level, turns: float) -> Tuple[bool, str]:
    world = World(level)
    sim = world.sim
    M = level.star_mass
    worlds = [b for b in world.bodies if b.kind == "world"]
    planets = [b for b in world.bodies if b.kind in ("world", "giant", "planet")]
    for b in worlds:
        _set_reference_orbit(world, b)
    max_da = {b: 0.0 for b in worlds}
    max_de = {b: 0.0 for b in worlds}
    cleared = 0
    samples = 24
    for _ in range(samples):
        events = world.advance(turns * level.turn_length / samples)
        for ev in events:
            gone = ev.get("gone") if ev["type"] == "merge" else ev.get("body")
            if gone is not None and gone.kind in ("world", "giant", "planet"):
                return False, f"{gone.name} {ev['type']}"
            if ev["type"] == "merge" and ev["keep"].kind == "world":
                return False, "debris hit a world"
            if gone is not None and gone.kind == "debris":
                cleared += 1
        for b in worlds:
            a, e = world.orbit_of(b)
            max_da[b] = max(max_da[b], abs(a / b.a0 - 1.0))
            max_de[b] = max(max_de[b], abs(e - b.e0))
    if any(p not in world.bodies for p in planets):
        return False, "planet lost"
    for b in worlds:
        if max_da[b] > 0.6 * ORBIT_DRIFT_FREE:
            return False, f"{b.name} drifts on its own ({max_da[b]:.2%})"
        if max_de[b] > 0.05:
            return False, f"{b.name} eccentricity wobbles {max_de[b]:.3f}"
    if cleared > 1:
        return False, f"{cleared} rocks clear themselves"
    for b_level, b in zip([x for x in level.bodies if x.kind == "world"], worlds):
        b_level.e_tol = 0.02 + 2.0 * max_de[b]
    return True, "ok"


def make_level(wave: int, rng: random.Random, max_attempts: int = 40) -> Level:
    """Generate star systems until one passes validation."""
    last = None
    for attempt in range(1, max_attempts + 1):
        level = generate_level(wave, rng)
        ok, why = validate_level(level)
        if ok:
            level.attempts = attempt
            return level
        last = (level, why)
    # Extremely unlikely; play the last one anyway rather than hang.
    last[0].attempts = max_attempts
    return last[0]


def _set_reference_orbit(world: "World", b: Body) -> None:
    """Remember a world's starting orbit (for damage, and the green ring)."""
    a, e = world.orbit_of(b)
    i = world.index_of(b)
    r = world.sim.pos[i] - world.sim.pos[0]
    v = world.sim.vel[i] - world.sim.vel[0]
    mu = G * (world.sim.m[0] + world.sim.m[i])
    v2 = float(v @ v)
    rr = float(np.hypot(*r))
    e_vec = ((v2 - mu / rr) * r - float(r @ v) * v) / mu
    b.a0, b.e0 = a, e
    b.varpi0 = math.atan2(e_vec[1], e_vec[0])


# =============================================================================
# The live physics world
# =============================================================================

class World:
    """The physics engine plus the list of game bodies, kept in step.

    Every non-star body is flagged as "launched" in the engine, which turns
    on collision checks and adaptive sub-stepping for it (solar_system.py
    sections 10-11): debris swinging close to a giant is integrated as
    carefully as your shot.

    advance(seconds) pays a "time debt" in fixed steps, exactly like the
    sandbox: with numba, thousands of steps per compiled call; Python only
    steps in for collisions (merges) and for the regular escape checks.
    Escape checks run at fixed simulated times (every turn_length / 150),
    so a copy of this world - the aim preview - makes exactly the same
    decisions and predicts the flight exactly.

    Consumers (callables) receive the step history - times, every body's
    position after each step, the body list and masses that go with it -
    for trails, kick measurements and the preview.
    """

    def __init__(self, level: Level, _copy_from: Optional["World"] = None):
        self.level = level
        if _copy_from is None:
            self.bodies = [Body(b.name, b.kind, b.color, b.radius, sub=b.sub, e_tol=b.e_tol,
                                trail_dt=b.trail_dt, trail=deque(maxlen=b.trail.maxlen))
                           for b in level.bodies]
            self.sim = NBodySystem(level.m, level.pos, level.vel, radii=level.R)
            self.sim.launched[:] = True
            self.sim.launched[0] = False
            self.check_dt = level.turn_length / CHECKS_PER_TURN
            self.next_check = self.check_dt
        else:
            src = _copy_from
            self.bodies = list(src.bodies)
            s = src.sim
            self.sim = NBodySystem(s.m, s.pos, s.vel, radii=s.R)
            self.sim.launched = s.launched.copy()
            self.sim.acc = s.acc.copy()
            self.sim.t = s.t
            self.check_dt = src.check_dt
            self.next_check = src.next_check
        self.is_copy = _copy_from is not None
        self.debt = 0.0
        self.consumers: List[Callable] = []
        self._alloc()

    def copy(self) -> "World":
        """An independent physics copy sharing the Body identities."""
        return World(self.level, _copy_from=self)

    # ------------------------------------------------------------ bookkeeping

    def index_of(self, b: Body) -> int:
        for i, x in enumerate(self.bodies):
            if x is b:
                return i
        raise ValueError(b.name)

    def count(self, kind: str) -> int:
        return sum(1 for b in self.bodies if b.kind == kind)

    def orbit_of(self, b: Body) -> Tuple[float, float]:
        """(semi-major axis, eccentricity) of b's orbit right now.

        Measured around the centre of mass of the star AND every planet
        inside b's orbit (what astronomers call Jacobi coordinates).  Why
        not just around the star?  Because giant planets swing the star
        around: a world orbiting outside a giant would appear to change its
        orbit by a few percent every giant-year, even though nothing is
        happening to it.  The planets inside an orbit act on it, on
        average, as if their mass sat at their common centre of mass, so
        measuring from there removes that wobble.  Debris and shots are
        too light or too transient to include.
        """
        i = self.index_of(b)
        sim = self.sim
        r_b = float(np.hypot(*(sim.pos[i] - sim.pos[0])))
        inner = [0] + [j for j, x in enumerate(self.bodies)
                       if x.kind in ("world", "giant", "planet") and j != i
                       and float(np.hypot(*(sim.pos[j] - sim.pos[0]))) < r_b]
        m_in = sim.m[inner]
        M_in = float(m_in.sum())
        c_pos = (m_in[:, None] * sim.pos[inner]).sum(0) / M_in
        c_vel = (m_in[:, None] * sim.vel[inner]).sum(0) / M_in
        a, e, _ = ss.osculating_elements(sim.pos[i] - c_pos, sim.vel[i] - c_vel,
                                         G * (M_in + sim.m[i]))
        return a, e

    def add(self, body: Body, mass: float, pos, vel) -> int:
        self._flush()
        self.sim.add_body(mass, pos, vel, body.radius, launched=True)
        self.bodies.append(body)
        self._alloc()
        return len(self.bodies) - 1

    def remove(self, i: int) -> Body:
        self._flush()
        self.sim.remove_body(i)
        b = self.bodies.pop(i)
        self._alloc()
        return b

    # ---------------------------------------------------------------- history

    def _alloc(self) -> None:
        n = self.sim.n
        if getattr(self, "hist_pos", None) is None or self.hist_pos.shape[1] != n:
            self._flush()
            self.hist_t = np.empty(HISTORY_CAPACITY)
            self.hist_pos = np.empty((HISTORY_CAPACITY, n, 2))
            self.vhalf = np.empty((n, 2))
        self.hist_len = getattr(self, "hist_len", 0)
        # Masses that go with the buffered history (merges change them).
        self.hist_m = self.sim.m.copy()

    def _flush(self) -> None:
        n = getattr(self, "hist_len", 0)
        if n:
            T = self.hist_t[:n]
            P = self.hist_pos[:n]
            for c in self.consumers:
                c(T, P, self.bodies, self.hist_m)
        self.hist_len = 0

    def _record(self) -> None:
        if self.hist_len >= HISTORY_CAPACITY:
            self._flush()
        self.hist_t[self.hist_len] = self.sim.t
        self.hist_pos[self.hist_len] = self.sim.pos
        self.hist_len += 1

    # ---------------------------------------------------------------- stepping

    def advance(self, seconds: float, budget: float = math.inf) -> List[dict]:
        """Simulate `seconds` more (plus any unpaid debt), within `budget`
        seconds of wall time.  Returns game events (merges, escapes)."""
        self.debt += seconds
        events: List[dict] = []
        start = time.perf_counter()
        if FAST.enabled:
            self._advance_compiled(events, start, budget)
        else:
            self._advance_numpy(events, start, budget)
        self._flush()
        return events

    def _advance_compiled(self, events, start, budget) -> None:
        sim, dt = self.sim, self.level.dt
        while True:
            if self.hist_pos.shape[1] != sim.n:
                self._alloc()
            room = HISTORY_CAPACITY - self.hist_len
            if room <= 0:
                self._flush()
                room = HISTORY_CAPACITY
            k, t, debt, status, h, _ = ss._k_run(
                sim.pos, sim.vel, sim.acc, sim.gm, sim.m, sim.R, sim.launched, sim.t,
                dt, self.debt, self.next_check, room, ss.SUBSTEP_ETA, ss.MAX_SUBSTEPS,
                self.hist_t, self.hist_pos, self.hist_len, self.vhalf)
            sim.t = t
            self.debt = debt
            self.hist_len += k
            if status == 2:
                self._run_checks(events)
            elif status == 1:
                self._flush()
                ev = sim.step(h)
                self.debt -= abs(h)
                if ev is not None:
                    events.append(self._on_merge(*ev))
                    self._alloc()
                if sim.t >= self.next_check:
                    self._run_checks(events)
            elif k < room:
                return                                    # debt paid
            if time.perf_counter() - start > budget:
                return

    def _advance_numpy(self, events, start, budget) -> None:
        sim, dt = self.sim, self.level.dt
        steps = 0
        while True:
            h = dt / sim.substeps_for(dt)
            if self.debt < h:
                return
            ev = sim.step(h)
            self.debt -= h
            if ev is not None:
                self._flush()
                events.append(self._on_merge(*ev))
                self._alloc()
            else:
                self._record()
            if sim.t >= self.next_check:
                self._run_checks(events)
            steps += 1
            if steps % 8 == 0 and time.perf_counter() - start > budget:
                return

    def _run_checks(self, events) -> None:
        """Escape checks, at fixed simulated times (see the class docs).

        A body past the edge that is moving outward on an escape trajectory
        (positive two-body energy with the star) is gone for good, and is
        removed.  Past twice the edge it is removed even if still bound:
        its gravity on the system is negligible out there, and it would be
        gone for many turns.
        """
        while self.next_check <= self.sim.t:
            self.next_check += self.check_dt
        self._flush()
        sim, edge = self.sim, self.level.edge
        r = sim.pos - sim.pos[0]
        v = sim.vel - sim.vel[0]
        rr = np.hypot(r[:, 0], r[:, 1])
        for i in range(sim.n - 1, 0, -1):
            if rr[i] <= edge:
                continue
            mu = G * (sim.m[0] + sim.m[i])
            eps = 0.5 * float(v[i] @ v[i]) - mu / rr[i]
            outward = float(r[i] @ v[i]) > 0
            if (eps > 0 and outward) or rr[i] > 2.0 * edge:
                pos = r[i].copy()
                body = self.remove(i)
                events.append({"type": "escape", "body": body, "pos": pos,
                               "unbound": eps > 0, "v_inf": math.sqrt(2 * eps) if eps > 0 else 0.0})

    def _on_merge(self, survivor: int, removed: int) -> dict:
        keep_before = survivor if survivor < removed else survivor + 1
        keep, gone = self.bodies[keep_before], self.bodies[removed]
        del self.bodies[removed]
        if not self.is_copy:          # a preview must not touch the live bodies
            keep.radius = float(self.sim.R[survivor])
        return {"type": "merge", "keep": keep, "gone": gone,
                "pos": (self.sim.pos[survivor] - self.sim.pos[0]).copy()}


# =============================================================================
# Measuring outcomes (used by the preview and at the end of each turn)
# =============================================================================

def orbital_energy(world: World, b: Body) -> float:
    """Two-body orbital energy of b with the star, per kg [J/kg].

        eps = v^2 / 2 - G (M + m) / r          (relative to the star)

    Negative = bound (orbiting).  Zero or positive = it escapes, which is
    exactly the test the escape checks use.
    """
    i = world.index_of(b)
    sim = world.sim
    r = sim.pos[i] - sim.pos[0]
    v = sim.vel[i] - sim.vel[0]
    return 0.5 * float(v @ v) - G * (sim.m[0] + sim.m[i]) / float(np.hypot(*r))


def escape_progress(eps0: float, eps: float) -> float:
    """How far a rock has been pushed toward escaping: 0 = no change,
    1 = it now has escape energy, negative = it was slowed (pushed inward).

        progress = (eps - eps0) / (0 - eps0)

    A comet on a stretched orbit has eps0 close to 0, so even a small
    kick makes big progress - that's why comets are the easy targets.
    """
    if eps0 >= 0:
        return 1.0
    return (eps - eps0) / (-eps0)


def orbit_damage(world: World, b: Body) -> float:
    """Total orbit damage (0-100) for world b given its orbit right now.

    Compares the orbit's size a and stretch e with the reference orbit:
        size     |a / a0 - 1| above ORBIT_DRIFT_FREE, reaching full damage
                 at ORBIT_DRIFT_FATAL
        stretch  |e - e0| beyond the world's natural wobble (e_tol),
                 reaching full damage ECC_DRIFT_FATAL beyond it
    """
    a, e = world.orbit_of(b)
    if not math.isfinite(a) or a <= 0:
        return 100.0
    drift = abs(a / b.a0 - 1.0)
    de = max(0.0, abs(e - b.e0) - b.e_tol)
    level = (max(0.0, drift - ORBIT_DRIFT_FREE) / (ORBIT_DRIFT_FATAL - ORBIT_DRIFT_FREE)
             + de / ECC_DRIFT_FATAL)
    return 100.0 * min(1.0, level)


# =============================================================================
# The aim preview
# =============================================================================

class Preview:
    """Runs the real future of the system with your shot added (see docs).

    Built from a copy of the live world, advanced a little each frame (all
    at once with numba).  Tracks the shot's path, the closest approach to
    every other body (where both are at that moment), and how the flight
    ends.  outcomes() then reads the EXACT result off the simulated future:
    how far each rock was pushed toward escape (or that it was cleared),
    and how much health each world would lose.
    """

    def __init__(self, world: World, shot: Body, mass: float, pos, vel, horizon: float):
        self.live = world
        self.world = world.copy()
        self.shot = shot
        # Starting energies of the debris, to measure progress against.
        self.eps0 = {b: orbital_energy(world, b) for b in world.bodies if b.kind == "debris"}
        self.world.add(shot, mass, pos, vel)
        self.horizon = horizon
        self.t0 = self.world.sim.t
        self.path: List[Tuple[float, float]] = []
        self.closest: Dict[Body, Tuple[float, float, np.ndarray, np.ndarray]] = {}
        self.cleared: Dict[Body, str] = {}
        self.lost: Dict[Body, str] = {}          # worlds destroyed / flung out
        self.world.consumers = [self._track]
        self.done = False
        self.outcome = ""
        self.outcome_pos: Optional[np.ndarray] = None
        self._last_path_t = -math.inf
        self._path_dt = horizon / 900.0
        self._outcomes = None

    def _track(self, T, P, bodies, m) -> None:
        try:
            s = next(i for i, b in enumerate(bodies) if b is self.shot)
        except StopIteration:
            return
        rel = P - P[:, :1, :]                            # relative to the star
        shot = rel[:, s, :]
        for k in range(len(T)):                          # path points, thinned by time
            if T[k] - self._last_path_t >= self._path_dt:
                self.path.append((float(shot[k, 0]), float(shot[k, 1])))
                self._last_path_t = T[k]
        d = rel - shot[:, None, :]
        dist = np.hypot(d[..., 0], d[..., 1])            # (steps, bodies)
        k_min = dist.argmin(axis=0)
        for j, b in enumerate(bodies):
            if j == 0 or j == s:
                continue
            k = k_min[j]
            dmin = float(dist[k, j])
            old = self.closest.get(b)
            if old is None or dmin < old[0]:
                self.closest[b] = (dmin, float(T[k]), rel[k, j].copy(), shot[k].copy())

    def step(self, budget: float) -> None:
        if self.done:
            return
        remaining = self.t0 + self.horizon - self.world.sim.t - self.world.debt
        events = self.world.advance(max(0.0, remaining), budget)
        self._outcomes = None
        for ev in events:
            gone = ev.get("gone") if ev["type"] == "merge" else ev.get("body")
            if gone is self.shot:
                self.done = True
                self.outcome_pos = ev["pos"]
                self.outcome = (f"hits {ev['keep'].name}" if ev["type"] == "merge"
                                else "leaves the system")
            elif ev["type"] == "merge" and ev["keep"] is self.shot:
                self.outcome = f"absorbs {gone.name}"
            if gone is not None and gone.kind == "world":
                self.lost[gone] = "FLUNG OUT" if ev["type"] == "escape" else "DESTROYED"
            elif ev["type"] == "merge" and ev["keep"].kind == "world" and gone.kind == "shot":
                self.lost.setdefault(ev["keep"], "HIT BY YOUR SHOT")
            if gone is not None and gone.kind == "debris":
                if ev["type"] == "escape":
                    self.cleared[gone] = "EJECTED" if ev["unbound"] else "LOST"
                else:
                    self.cleared[gone] = {"star": "SUNK", "giant": "POCKETED", "planet": "CRASHED",
                                          "shot": "DIRECT HIT"}.get(ev["keep"].kind, "")
        if (self.world.sim.t + self.world.debt >= self.t0 + self.horizon - 1e-6
                and self.world.debt < self.world.level.dt):
            self.done = True

    def outcomes(self) -> Dict[Body, Tuple[str, float]]:
        """Per body: ("rock", escape progress), ("cleared", how),
        ("world", health it would lose) or ("lost", what happens to a
        world) - as of the end of the preview."""
        if self._outcomes is not None:
            return self._outcomes
        out: Dict[Body, Tuple[str, float]] = {}
        for b, how in self.lost.items():
            out[b] = ("lost", how)
        for b, how in self.cleared.items():
            if how:
                out[b] = ("cleared", how)
        for b in self.world.bodies:
            if b.kind == "debris" and b in self.eps0 and b not in out:
                out[b] = ("rock", escape_progress(self.eps0[b], orbital_energy(self.world, b)))
            elif b.kind == "world" and b not in out:
                out[b] = ("world", max(0.0, orbit_damage(self.world, b) - b.orbit_damage))
        self._outcomes = out
        return out

    @property
    def progress(self) -> float:
        return min(1.0, (self.world.sim.t - self.t0) / max(self.horizon, 1.0))


# =============================================================================
# The game rules
# =============================================================================

@dataclass
class Card:
    shot: ShotType
    used: bool = False


@dataclass
class Popup:
    text: str
    color: Tuple[int, int, int]
    pos: Optional[np.ndarray]      # relative to the star, or None = screen centre
    born: float
    big: bool = False


def load_best() -> int:
    try:
        with open(BEST_SCORE_FILE) as f:
            return int(json.load(f).get("best", 0))
    except Exception:
        return 0


def save_best(best: int) -> None:
    try:
        with open(BEST_SCORE_FILE, "w") as f:
            json.dump({"best": int(best)}, f)
    except Exception:
        pass


class Game:
    """All the rules, with no graphics (so it can be tested headlessly).

    States:  "aim" -> fire() -> "flight" -> (turn ends) -> "aim" ...
             "clear" (between systems)   "over" (game over)
    """

    def __init__(self, seed: Optional[int] = None, best: int = 0):
        self.seed = seed if seed is not None else random.randrange(1 << 30)
        self.rng = random.Random(self.seed)
        self.score = 0
        self.best = best
        self.wave = 0
        self.streak = 0
        self.turns = 0
        self.popups: List[Popup] = []
        self.over_reason = ""
        self.state = "aim"
        self.tray: List[Card] = self._new_tray()
        self.selected = 0
        self.trays_done = 0
        self.time_flows = True               # planets keep moving while you aim
        self.pace_i = PACE_CHOICES.index(1.0)
        self.turn_shot: Optional[ShotType] = None    # the last shot fired...
        self.turn_t0 = 0.0                           # ...when...
        self.turn_clears = 0                         # ...and what it has cleared
        self.pending_fire: Optional[Tuple[float, float, float, float]] = None
        self.clear_timer = 0.0
        self._start_wave()

    # ----------------------------------------------------------------- setup

    def _new_tray(self) -> List[Card]:
        types = list(SHOT_TYPES.values())
        weights = [t.weight for t in types]
        return [Card(self.rng.choices(types, weights)[0]) for _ in range(TRAY_SIZE)]

    def _start_wave(self) -> None:
        self.wave += 1
        self.level = make_level(self.wave, self.rng)
        self.world = World(self.level)
        for b in self.world.bodies:
            if b.kind == "world":
                _set_reference_orbit(self.world, b)
        self.world.consumers = [self._trail_consumer]
        self.state = "aim"
        self.pending_fire = None
        self.shots: List[Body] = []
        self.turn_eps0: Dict[Body, float] = {}
        self._popup(f"{self.level.name}  -  wave {self.wave}", (255, 214, 92), None, big=True)

    def _popup(self, text, color, pos, big=False) -> None:
        self.popups.append(Popup(text, color, None if pos is None else np.array(pos, float),
                                 time.monotonic(), big))
        self.popups = self.popups[-14:]

    # ---------------------------------------------------------------- trails

    @staticmethod
    def _trail_consumer(T, P, bodies, m) -> None:
        """Sample trail points (relative to the star) at each body's interval."""
        rel = P - P[:, :1, :]
        n = len(T)
        for j, b in enumerate(bodies):
            if j == 0:
                continue
            if b.trail_last is None:
                b.trail_last = float(T[0]) - b.trail_dt
            count = int((T[-1] - b.trail_last) // b.trail_dt)
            if count <= 0:
                continue
            first = max(1, count - (b.trail.maxlen or count) + 1)
            targets = b.trail_last + b.trail_dt * np.arange(first, count + 1)
            idx = np.unique(np.minimum(np.searchsorted(T, targets), n - 1))
            b.trail.extend(map(tuple, rel[idx, j].tolist()))
            b.trail_last = float(T[idx[-1]])

    # ----------------------------------------------------------------- aiming

    @property
    def card(self) -> Optional[Card]:
        if 0 <= self.selected < len(self.tray) and not self.tray[self.selected].used:
            return self.tray[self.selected]
        return None

    def select(self, i: int) -> None:
        if 0 <= i < len(self.tray) and not self.tray[i].used:
            self.selected = i

    def speed_range(self, shot: ShotType) -> Tuple[float, float]:
        """Slowest and fastest launch speed [m/s] for this shot.

        The slowest is just above the escape speed at the edge,
        sqrt(2 G M / edge): anything slower is bound to the star from the
        start and could never leave - it would end up as debris.
        """
        v_esc = math.sqrt(2 * G * self.level.star_mass / (LAUNCH_RADIUS * self.level.edge))
        return 1.02 * v_esc, max(shot.speeds[1] * self.level.v_unit, 1.5 * v_esc)

    def make_shot(self, shot: ShotType, launch_angle: float, direction: float, speed: float,
                  world: Optional[World] = None) -> Tuple[Body, float, np.ndarray, np.ndarray]:
        """The body, mass, position and velocity a shot would start with.

        Used identically by the preview and by fire(), which is what makes
        the preview exact.  The launch point is on the edge ring at
        `launch_angle`; `direction` and `speed` are relative to the star
        (whose position and velocity are taken from `world`, default live).
        """
        sim = (world or self.world).sim
        mass = shot.mass(self.level.star_mass)
        body = Body(shot.name, "shot", shot.color, shot.radius(mass), shot=shot)
        body.trail_dt = self.level.turn_length / 1200.0
        body.trail = deque(maxlen=1400)
        r = LAUNCH_RADIUS * self.level.edge
        pos = sim.pos[0] + r * np.array([math.cos(launch_angle), math.sin(launch_angle)])
        vel = sim.vel[0] + speed * np.array([math.cos(direction), math.sin(direction)])
        mu = G * (sim.m[0] + mass)
        eps = 0.5 * speed * speed - mu / r
        body.v_inf_in = math.sqrt(2 * eps) if eps > 0 else 0.0
        return body, mass, pos, vel

    def pace(self) -> float:
        """THE pace of time, the same while aiming and in flight:
        simulated seconds per real second (, and . change it, F speeds it up)."""
        return self.level.turn_length / TURN_REAL_SECONDS * PACE_CHOICES[self.pace_i]

    def in_window(self) -> bool:
        """Is the last shot's scoring window still open?

        A shot gets the credit (its multiplier and combo) for everything
        cleared within one turn length of its launch - even after its turn
        has ended and you're aiming the next one - until the next launch.
        """
        return (self.turn_shot is not None
                and self.world.sim.t - self.turn_t0 < self.level.turn_length)

    def launch_base(self, lead_real: float) -> World:
        """A copy of the system at the next LAUNCH MOMENT (see below).

        Time keeps flowing while you aim, but the aim preview is only exact
        if it starts from the very state the shot will launch from.  So the
        preview is computed from a moment slightly AHEAD: a copy of the
        live system is advanced by `lead_real` seconds' worth of aiming
        time.  It stops on a step boundary - a moment the live system will
        pass through exactly, because it takes the very same steps.  When
        you fire, the live system runs on to that moment and the shot
        launches there (request_fire), so the preview is still exact.
        """
        base = self.world.copy()
        if self.time_flows and self.state == "aim":
            base.advance(self.pace() * lead_real)
            base.debt = 0.0
        return base

    def preview(self, launch_angle: float, direction: float, speed: float,
                base: Optional[World] = None) -> Optional[Preview]:
        """The exact future if this shot launches from `base` (default: now)."""
        card = self.card
        if card is None or self.state != "aim":
            return None
        body, mass, pos, vel = self.make_shot(card.shot, launch_angle, direction, speed,
                                              world=base)
        horizon = self.level.turn_length * self.level.preview_fraction
        pv = Preview(base if base is not None else self.world, body, mass, pos, vel, horizon)
        pv.launch_t = pv.t0
        return pv

    def request_fire(self, launch_angle: float, direction: float, speed: float,
                     launch_t: float) -> bool:
        """Fire at simulated time launch_t (now, or a launch moment ahead)."""
        if self.card is None or self.state != "aim" or launch_t < self.world.sim.t:
            return False
        self.pending_fire = (launch_angle, direction, speed, launch_t)
        return True

    # ------------------------------------------------------------------ turns

    def fire(self, launch_angle: float, direction: float, speed: float) -> bool:
        card = self.card
        if card is None or self.state != "aim":
            return False
        body, mass, pos, vel = self.make_shot(card.shot, launch_angle, direction, speed)
        self.world.add(body, mass, pos, vel)
        card.used = True
        if self.turn_shot is not None:          # close the previous shot's window
            self.streak = self.streak + 1 if self.turn_clears else 0
        self.turn_shot = card.shot
        self.shots = [body]
        # Debris energies at launch, to measure each rock's progress toward
        # escape at the end of the turn (KICK points).
        self.turn_eps0 = {b: orbital_energy(self.world, b) for b in self.world.bodies
                          if b.kind == "debris"}
        self.turn_t0 = self.world.sim.t
        self.turn_clears = 0
        self.turn_points = 0
        self.state = "flight"
        self.turns += 1
        return True

    def discard(self, i: int) -> None:
        if self.state == "aim" and 0 <= i < len(self.tray) and not self.tray[i].used:
            self.tray[i].used = True
            self._add_points(-DISCARD_COST, f"discarded  -{DISCARD_COST}", (200, 140, 140), None)
            self._after_card_used()

    def ability(self, retro: bool = False) -> bool:
        """SPACE during a flight: split the Splitter or fire the Thruster."""
        if self.state != "flight":
            return False
        for b in list(self.shots):
            if b.shot is None or b.shot.ability is None or b.ability_used:
                continue
            if b not in self.world.bodies:
                continue
            i = self.world.index_of(b)
            sim = self.world.sim
            v_rel = sim.vel[i] - sim.vel[0]
            speed = float(np.hypot(*v_rel))
            if speed <= 0:
                continue
            u = v_rel / speed
            if b.shot.ability == "burn":
                # A rocket burn: the exhaust carries momentum away, so the
                # shot alone changes speed.
                sim.vel[i] += (-1 if retro else 1) * BURN_FRACTION * speed * u
                b.ability_used = True
                self._popup("BRAKE!" if retro else "BURN!", b.color, sim.pos[i] - sim.pos[0])
                return True
            if b.shot.ability == "split":
                # Three equal pieces: one keeps going, two fly off sideways
                # at +/- SPLIT_SPREAD of the speed.  Their momenta add up to
                # the original (total momentum is conserved).
                m, p, v = float(sim.m[i]), sim.pos[i].copy(), sim.vel[i].copy()
                perp = np.array([-u[1], u[0]])
                self.world.remove(i)
                piece_r = b.shot.radius(m / 3)
                offset = 4 * piece_r * perp
                for sign in (0, 1, -1):
                    piece = Body(b.name, "shot", b.color, piece_r, shot=b.shot,
                                 ability_used=True, v_inf_in=b.v_inf_in,
                                 trail_dt=b.trail_dt, trail=deque(b.trail, maxlen=b.trail.maxlen))
                    self.world.add(piece, m / 3, p + sign * offset,
                                   v + sign * SPLIT_SPREAD * speed * perp)
                    self.shots.append(piece)
                self.shots.remove(b)
                self._popup("SPLIT!", b.color, p - sim.pos[0])
                return True
        return False

    def update(self, real_dt: float, fast: bool = False, budget: float = math.inf) -> None:
        """Advance the game by one frame of real time."""
        now = time.monotonic()
        self.popups = [p for p in self.popups if now - p.born < (3.0 if p.big else 1.8)]
        if self.state == "clear":
            self.clear_timer -= real_dt
            if self.clear_timer <= 0:
                self._start_wave()
            return
        if self.state == "aim":
            self._update_aiming(real_dt, budget)
            return
        if self.state != "flight":
            return
        seconds = self.pace() * (FAST_FORWARD_FACTOR if fast else 1.0) * real_dt
        events = self.world.advance(seconds, budget)
        if self.world.debt > self.pace() * 0.25:
            self.world.debt = 0.0              # CPU can't keep up: just go slower
        for ev in events:
            self._handle_event(ev)
            if self.state == "over":
                return
        # The turn ends as soon as your shot is gone (left the system or
        # crashed) and every rock it gave escape energy has left - then you
        # can aim again while everything keeps moving.  A shot still flying
        # after a full turn length is trapped in orbit and becomes debris.
        # Anything the shot sets in motion keeps happening afterwards (time
        # never stops), and clears within one turn length of its launch
        # still count for it (in_window).
        elapsed = self.world.sim.t - self.turn_t0
        shots_alive = any(b in self.world.bodies for b in self.shots)
        leaving = any(b.kind == "debris" and orbital_energy(self.world, b) > 0
                      for b in self.world.bodies)
        if (not shots_alive and not leaving) \
                or (elapsed >= self.level.turn_length and not leaving) \
                or elapsed >= TURN_ESCAPE_EXTENSION * self.level.turn_length:
            self._end_turn()

    def _update_aiming(self, real_dt: float, budget: float) -> None:
        """Time flows while you aim; a requested shot launches on its moment.

        The system is simply simulated on (true physics: debris can hit a
        world or wander into a giant while you think).  With a pending
        shot, the live system is run up to EXACTLY the launch moment (one
        of its own step boundaries, see launch_base), then the shot fires.
        """
        world = self.world
        step = self.pace() * real_dt if self.time_flows else 0.0
        margin = 0.25 * self.level.dt / ss.MAX_SUBSTEPS     # far less than any step
        events: List[dict] = []
        if self.pending_fire is not None:
            launch_t = self.pending_fire[3]
            remaining = launch_t - world.sim.t
            if remaining > margin:
                if world.debt + step + margin >= remaining:
                    # Owe exactly up to the launch moment and not a step more.
                    events = world.advance(remaining - world.debt + margin, budget)
                else:
                    events = world.advance(step, budget)
            for ev in events:
                self._handle_event(ev)
            if self.state != "aim":
                self.pending_fire = None
                return
            if launch_t - world.sim.t <= margin:
                theta, phi, speed, _ = self.pending_fire
                self.pending_fire = None
                world.debt = 0.0
                self.fire(theta, phi, speed)
                return
        elif step > 0:
            events = world.advance(step, budget)
            if world.debt > self.pace() * 0.25:
                world.debt = 0.0                     # CPU can't keep up: go slower
            for ev in events:
                self._handle_event(ev)
        if events and self.state == "aim":
            self._check_board()

    # ---------------------------------------------------------------- scoring

    def _add_points(self, pts: int, text: str, color, pos, big=False) -> None:
        self.score += pts
        if self.state == "flight":
            self.turn_points += pts
        self._popup(text, color, pos, big)

    def _clear(self, how: str, body: Body, pos) -> None:
        """Score one cleared piece of debris (see the docs for multipliers).

        Clears within a shot's window (in_window) count for that shot, with
        its multiplier, combo and streak - even if they happen after its
        turn ended.  Debris that clears itself outside any window (time
        keeps flowing) scores the base points only.
        """
        if self.state != "flight" and not self.in_window():
            pts = POINTS[how]
            self._add_points(pts, f"{how} +{pts}  (on its own)", (230, 210, 140), pos)
            return
        self.turn_clears += 1
        mult = self.turn_shot.mult
        streak = 1.0 + STREAK_BONUS * min(self.streak, STREAK_MAX)
        pts = int(round(POINTS[how] * mult * self.turn_clears * streak))
        extra = f"  COMBO x{self.turn_clears}" if self.turn_clears > 1 else ""
        self._add_points(pts, f"{how} +{pts}{extra}", (255, 225, 110), pos,
                         big=self.turn_clears > 1)

    def _game_over(self, reason: str) -> None:
        if self.state == "over":
            return
        self.state = "over"
        self.over_reason = reason
        if self.score > self.best:
            self.best = self.score
            save_best(self.best)
        self._popup("GAME OVER", (255, 120, 90), None, big=True)

    def _handle_event(self, ev: dict) -> None:
        if ev["type"] == "escape":
            b = ev["body"]
            if b.kind == "debris":
                self._clear("EJECTED" if ev["unbound"] else "LOST", b, ev["pos"])
            elif b.kind == "shot":
                gain = (ev["v_inf"] - b.v_inf_in) / 1000.0
                if ev["unbound"] and gain >= 0.5 and b.v_inf_in > 0:
                    pts = int(ASSIST_POINTS_PER_KMS * gain * self.turn_shot.mult)
                    self._add_points(pts, f"GRAVITY ASSIST +{gain:.1f} km/s  +{pts}",
                                     (150, 255, 200), ev["pos"])
            elif b.kind == "world":
                self._game_over(f"{b.name} was flung out of its system.")
            elif b.kind in ("giant", "planet"):
                self._popup(f"{b.name} ejected!", b.color, ev["pos"])
            return
        keep, gone, pos = ev["keep"], ev["gone"], ev["pos"]
        if gone.kind == "world":
            self._game_over(f"{gone.name} was destroyed by {keep.name}.")
            return
        if gone.kind == "debris":
            if keep.kind == "star":
                self._clear("SUNK", gone, pos)
            elif keep.kind == "giant":
                self._clear("POCKETED", gone, pos)
            elif keep.kind == "planet":
                self._clear("CRASHED", gone, pos)
            elif keep.kind == "shot":
                self._clear("DIRECT HIT", gone, pos)
            elif keep.kind == "world":
                keep.impact_damage += WORLD_HIT_DAMAGE
                self._add_points(WORLD_HIT_POINTS, f"{keep.name} HIT  {WORLD_HIT_POINTS}",
                                 (255, 110, 90), pos, big=True)
                if keep.health <= 0:
                    self._game_over(f"{keep.name} was wrecked by impacts.")
            else:
                self._popup("debris merged", (170, 170, 170), pos)
        elif gone.kind == "shot":
            if keep.kind == "world":
                keep.impact_damage += 2 * WORLD_HIT_DAMAGE
                self._add_points(2 * WORLD_HIT_POINTS, f"{keep.name} HIT  {2 * WORLD_HIT_POINTS}",
                                 (255, 110, 90), pos, big=True)
                if keep.health <= 0:
                    self._game_over(f"{keep.name} was wrecked by your shot.")
            elif keep.kind in ("star", "giant", "planet"):
                self._popup(f"swallowed by {keep.name}", (200, 200, 200), pos)
        elif gone.kind in ("giant", "planet"):
            self._popup(f"{gone.name} absorbed by {keep.name}!", gone.color, pos, big=True)

    def _end_turn(self) -> None:
        """Tally the turn: strays, kicks, world damage, streak, tray, waves."""
        world = self.world
        # Shots still bound in the system become debris (true physics: they
        # stay, and keep pulling on everything).
        for b in self.shots:
            if b in world.bodies:
                b.kind, b.sub = "debris", "stray"
                b.trail_dt = self.level.turn_length / 300.0
                i = world.index_of(b)
                self._popup(f"Your {b.name} is stuck in orbit - it's debris now!", b.color,
                            world.sim.pos[i] - world.sim.pos[0], big=True)
        # KICK points for rocks shoved well toward escape but not cleared.
        for b, eps0 in self.turn_eps0.items():
            if b not in world.bodies or b.kind != "debris":
                continue
            prog = escape_progress(eps0, orbital_energy(world, b))
            if prog >= 0.2:
                i = world.index_of(b)
                pts = int(KICK_POINTS * min(prog, 1.0) * self.turn_shot.mult)
                self._add_points(pts, f"KICK {prog:.0%} +{pts}", (200, 200, 255),
                                 world.sim.pos[i] - world.sim.pos[0])
        # World orbits.
        for b in [x for x in world.bodies if x.kind == "world"]:
            self._assess_world(b)
            if self.state == "over":
                return
        self.shots = []
        self.state = "aim"
        self._after_card_used()

    def _assess_world(self, b: Body) -> None:
        a, _ = self.world.orbit_of(b)
        if not math.isfinite(a) or a <= 0:
            self._game_over(f"{b.name} is no longer bound to its star.")
            return
        dmg = orbit_damage(self.world, b)
        if dmg > b.orbit_damage + 0.5:
            lost = dmg - b.orbit_damage
            b.orbit_damage = dmg
            pts = -int(HEALTH_POINT_COST * lost)
            i = self.world.index_of(b)
            self._add_points(pts, f"{b.name} orbit shifted  -{lost:.0f} health  {pts}",
                             (255, 150, 100), self.world.sim.pos[i] - self.world.sim.pos[0])
        if b.health <= 0:
            self._game_over(f"{b.name}'s orbit was pushed out of the habitable zone.")

    def _after_card_used(self) -> None:
        """New tray + incoming comets once all cards are used; wave checks."""
        if self.state == "over":
            return
        if all(c.used for c in self.tray):
            self.tray = self._new_tray()
            self.selected = 0
            self.trays_done += 1
            n = comets_per_tray(self.wave, self.trays_done)
            for _ in range(n):
                self._spawn_comet()
            if n:
                self._popup(f"Incoming: {n} comet{'s' if n > 1 else ''}!", (175, 225, 255), None)
        elif self.card is None:
            self.selected = next(i for i, c in enumerate(self.tray) if not c.used)
        self._check_board()

    def _check_board(self) -> None:
        """Overrun (game over) or clean (next system)?"""
        if self.state == "over":
            return
        debris = self.world.count("debris")
        if debris >= DEBRIS_CAP:
            self._game_over(f"OVERRUN: {debris} pieces of debris.")
        elif debris == 0:
            bonus = WAVE_CLEAR_BONUS * self.wave
            self.score += bonus
            self._popup(f"SYSTEM CLEAN!  +{bonus}", (140, 255, 170), None, big=True)
            self.state = "clear"
            self.clear_timer = 2.5

    def _spawn_comet(self) -> None:
        m, p, v, radius = _comet_state(self.level, self.rng, 0.9 * self.level.edge)
        sim = self.world.sim
        k = self.world.count("debris") + 1
        body = Body(f"Comet {k}", "debris", (175, 225, 255), radius, sub="comet",
                    trail_dt=self.level.turn_length / 400.0, trail=deque(maxlen=260))
        self.world.add(body, m, sim.pos[0] + p, sim.vel[0] + v)


# =============================================================================
# The pygame front end
# =============================================================================

UI_BG = (5, 6, 14)
UI_TEXT = (215, 222, 240)
UI_DIM = (140, 150, 175)
UI_GOLD = (255, 214, 92)
UI_RED = (255, 110, 90)
UI_GREEN = (120, 240, 150)
AIM_FULL_DRAG = 300.0          # px (at 100% UI) of drag for the fastest launch

HELP_TEXT = [
    "GRAVITY BILLIARDS",
    "",
    "Clear the debris (grey rocks, blue comets) with your shot's gravity:",
    "eject it (300), sink it in the star (400), crash it into a giant (300).",
    "Protect the inhabited worlds (health ring; dashed green = safe orbit).",
    "",
    "Flybys kick:  dv ~ 2 G M / (distance x relative speed)",
    "  - pass CLOSE, and fly ALONG with a rock (low relative speed)",
    "  - passing IN FRONT of a rock flings it outward; BEHIND drops it",
    "  - comets near the star need only a small push to escape",
    "  - lighter shots score more; heavy ones also shove your worlds",
    "The dashed line is the exact future: '+62% to escape', 'EJECTED!',",
    "'-12 health' are what WILL happen (later waves show less of it).",
    "",
    "1/2/3 or click        choose a shot      right-click card: discard",
    "click the ring + drag aim (length = speed); release keeps the aim",
    "LEFT/RIGHT, wheel     rotate aim         UP/DOWN  speed",
    "A / D                 move along ring    SHIFT    10x finer",
    "SPACE / ENTER         fire               right-click  clear aim",
    "T                     freeze / resume time while aiming   , .  pace",
    "In flight: SPACE ability (Shift+SPACE brake), hold F fast-forward",
    "P pause   H help   Esc quit",
]


class GameApp:
    """Window, input and drawing for Game (all rules live in Game)."""

    def __init__(self, width: int = 1280, height: int = 800, seed: Optional[int] = None,
                 ui_scale: Optional[float] = None, jit: bool = True):
        auto = ss.enable_hidpi()
        self.ui = ui_scale or auto
        pygame.init()
        pygame.display.set_caption("Gravity Billiards")
        info = pygame.display.Info()
        dw = getattr(info, "current_w", 0) or 10 ** 5
        dh = getattr(info, "current_h", 0) or 10 ** 5
        self.screen = pygame.display.set_mode(
            (int(min(width * self.ui, dw * 0.92)), int(min(height * self.ui, dh * 0.92))),
            pygame.RESIZABLE)
        pygame.key.set_repeat(220, 28)
        self.clock = pygame.time.Clock()
        self.font = ss.make_font(self.px(16))
        self.font_small = ss.make_font(self.px(14))
        self.font_big = ss.make_font(self.px(30), bold=True)
        self.font_huge = ss.make_font(self.px(46), bold=True)
        self.labels: Dict = {}
        self.starfield = None
        self.glow = {}
        self.draw_time = 0.004
        self.seed = seed
        self.paused = False
        self.show_help = False
        self.aim: Optional[Dict[str, float]] = None
        self.dragging = False
        self.mouse = (0, 0)
        self.card_rects: List = []
        self.preview: Optional[Preview] = None
        self.preview_ready: Optional[Preview] = None
        self.preview_key = None
        self.lead = LAUNCH_LEAD_MIN
        self.camera = ss.Camera(1.0)
        self.camera.log_mode = True
        self._busy("Compiling physics (first run only)..." if jit and ss._numba is not None
                   and not FAST.enabled else "Starting...")
        if not FAST.enabled:
            init_fast_physics(jit)
        self.new_game()

    # ---------------------------------------------------------------- helpers

    def px(self, v: float) -> int:
        return max(1, int(round(v * self.ui)))

    def _busy(self, text: str) -> None:
        """Show a message right away (before something slow)."""
        self.screen.fill(UI_BG)
        w, h = self.screen.get_size()
        t = self.font.render(text, True, UI_TEXT)
        self.screen.blit(t, t.get_rect(center=(w // 2, h // 2)))
        pygame.display.flip()
        pygame.event.pump()

    def new_game(self) -> None:
        self._busy("Generating a star system...")
        self.game = Game(seed=self.seed, best=load_best())
        self._fit_camera()
        self.aim = None
        self.preview = None

    def _fit_camera(self) -> None:
        lv = self.game.level
        self.camera.center = np.zeros(2)
        self.camera.log_r0 = 0.5 * lv.a_in
        self.camera.log_edge = 1.08 * lv.edge
        self._level_seen = lv

    def label(self, text: str, color=UI_TEXT, font=None):
        font = font or self.font_small
        key = (text, color, id(font))
        surf = self.labels.get(key)
        if surf is None:
            if len(self.labels) > 600:
                self.labels.clear()
            surf = self.labels[key] = font.render(text, True, color)
        return surf

    def to_screen(self, rel) -> np.ndarray:
        """Star-relative world position(s) -> screen pixels (log view)."""
        return self.camera.world_to_screen(rel, self.screen.get_size())

    def body_px(self, b: Body) -> float:
        """Drawn radius: grows with the log of the true radius (like the sandbox)."""
        r = max(b.radius, 1.0)
        px = 3.0 + 5.0 * (math.log10(r / 1000.0) - 3.0)
        floor = 3.5 if b.kind == "debris" else 3.0
        return max(floor, px) * self.ui

    # ------------------------------------------------------------------- aim

    def launch_px(self, theta: float) -> np.ndarray:
        r = LAUNCH_RADIUS * self.game.level.edge
        return self.to_screen(np.array([r * math.cos(theta), r * math.sin(theta)]))

    def _world_dir_from_screen(self, theta: float, d_screen: np.ndarray) -> Optional[float]:
        """World direction of a screen-space drag at the launch point.

        The log map squashes distances along the radius but not across it,
        so a drag's screen direction differs from the world direction.
        Step one pixel along the drag, map both points back to the world,
        and take the direction between them.
        """
        n = float(np.hypot(*d_screen))
        if n < 1e-9:
            return None
        p0 = self.launch_px(theta)
        u = d_screen / n
        size = self.screen.get_size()
        w0 = self.camera.screen_to_world(p0[0], p0[1], size)
        w1 = self.camera.screen_to_world(p0[0] + u[0], p0[1] + u[1], size)
        d = w1 - w0
        return math.atan2(d[1], d[0])

    def _screen_dir(self, theta: float, phi: float) -> np.ndarray:
        """Screen direction (unit) of world direction phi at the launch point."""
        r = LAUNCH_RADIUS * self.game.level.edge
        w0 = np.array([r * math.cos(theta), r * math.sin(theta)])
        step = 1e-4 * r
        w1 = w0 + step * np.array([math.cos(phi), math.sin(phi)])
        s0, s1 = self.to_screen(w0), self.to_screen(w1)
        d = s1 - s0
        n = float(np.hypot(*d))
        return d / n if n > 0 else np.array([1.0, 0.0])

    def _speed_from_drag(self, length_px: float) -> float:
        lo, hi = self.game.speed_range(self.game.card.shot)
        f = min(max(length_px / self.ui, 0.0), AIM_FULL_DRAG) / AIM_FULL_DRAG
        return lo * (hi / lo) ** f

    def _drag_from_speed(self, speed: float) -> float:
        lo, hi = self.game.speed_range(self.game.card.shot)
        f = math.log(max(speed, lo) / lo) / math.log(hi / lo)
        return f * AIM_FULL_DRAG * self.ui

    def _clamp_speed(self) -> None:
        if self.aim is not None and self.game.card is not None:
            lo, hi = self.game.speed_range(self.game.card.shot)
            self.aim["speed"] = min(max(self.aim["speed"], lo), hi)

    def _aim_key(self):
        g = self.game
        return (g.selected, g.card.shot.key, round(self.aim["theta"], 7),
                round(self.aim["phi"], 7), round(self.aim["speed"], 3), g.turns, g.wave,
                g.time_flows, g.pace_i)

    def _update_preview(self, budget: float) -> None:
        """Keep an exact preview for the current aim, while time flows.

        Each preview starts at a launch moment slightly ahead (Game.launch_base).
        When the live system reaches that moment the preview is stale, and
        a new one is built from the next launch moment - so the dashed line
        follows the moving planets.  The newest finished preview stays on
        screen while the next one computes, so nothing flickers.  The lead
        adapts: about 2.5x the time a preview takes to compute, so it's
        always ready before its moment arrives (instant with numba).
        """
        g = self.game
        if g.state != "aim" or self.aim is None or g.card is None:
            self.preview = self.preview_ready = None
            self.preview_key = None
            return
        key = self._aim_key()
        now_t = g.world.sim.t
        stale = (self.preview is not None and g.time_flows
                 and self.preview.launch_t <= now_t)
        if g.pending_fire is None and (key != self.preview_key or stale):
            if stale and not self.preview.done:
                self.lead = min(self.lead * 2.0, LAUNCH_LEAD_MAX)   # it wasn't ready in time
            if key != self.preview_key:
                self.preview_ready = None                 # old aim: don't show it
            base = g.launch_base(self.lead)
            self.preview = g.preview(self.aim["theta"], self.aim["phi"], self.aim["speed"],
                                     base=base)
            self.preview_key = key
            self._preview_started = time.perf_counter()
        if self.preview is not None and not self.preview.done:
            self.preview.step(budget)
            if self.preview.done:
                took = time.perf_counter() - self._preview_started
                target = min(max(2.5 * took + 0.05, LAUNCH_LEAD_MIN), LAUNCH_LEAD_MAX)
                self.lead += 0.3 * (target - self.lead)
                self.preview_ready = self.preview
        if self.preview_ready is not None and g.time_flows \
                and self.preview_ready.launch_t <= now_t and self.preview_ready is not self.preview:
            self.preview_ready = None                     # its moment has passed

    def shown_preview(self) -> Optional[Preview]:
        """The preview to draw: the newest finished one, else the one computing."""
        return self.preview_ready or self.preview

    def _fire(self) -> None:
        """Fire at the launch moment of the preview on screen (exact)."""
        g = self.game
        if self.aim is None or g.card is None or g.pending_fire is not None:
            return
        now_t = g.world.sim.t
        launch_t = None
        for pv in (self.preview_ready, self.preview):
            if pv is not None and self.preview_key == self._aim_key() and pv.launch_t >= now_t:
                launch_t = pv.launch_t
                break
        if launch_t is None:
            launch_t = g.launch_base(LAUNCH_LEAD_MIN).sim.t
        g.request_fire(self.aim["theta"], self.aim["phi"], self.aim["speed"], launch_t)

    # ----------------------------------------------------------------- input

    def handle_events(self) -> bool:
        g = self.game
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                return False
            if ev.type == pygame.KEYDOWN:
                if not self._key(ev):
                    return False
            elif ev.type == pygame.MOUSEMOTION:
                self.mouse = ev.pos
                if self.dragging and self.aim is not None and g.pending_fire is None:
                    d = np.array(ev.pos, float) - self.launch_px(self.aim["theta"])
                    phi = self._world_dir_from_screen(self.aim["theta"], d)
                    if phi is not None and np.hypot(*d) > 4 * self.ui:
                        self.aim["phi"] = phi
                        self.aim["speed"] = self._speed_from_drag(float(np.hypot(*d)))
            elif ev.type == pygame.MOUSEBUTTONDOWN:
                self.mouse = ev.pos
                card = self._card_at(ev.pos)
                if ev.button == 1 and card is not None:
                    g.select(card)
                    self._clamp_speed()
                elif ev.button == 3 and card is not None:
                    g.discard(card)
                elif ev.button == 1 and g.state == "aim" and g.card is not None \
                        and g.pending_fire is None:
                    w, h = self.screen.get_size()
                    theta = math.atan2(-(ev.pos[1] - h / 2), ev.pos[0] - w / 2)
                    lo, _ = g.speed_range(g.card.shot)
                    self.aim = {"theta": theta, "phi": theta + math.pi, "speed": lo}
                    self.dragging = True
                elif ev.button == 3 and g.pending_fire is None:
                    self.aim = None
            elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
                self.dragging = False
            elif ev.type == pygame.MOUSEWHEEL:
                shift = bool(pygame.key.get_mods() & pygame.KMOD_SHIFT)
                if self.aim is not None and g.state == "aim" and g.pending_fire is None:
                    self.aim["phi"] += math.radians(ev.y * (0.01 if shift else 0.1))
                else:
                    self.camera.log_r0 = min(max(self.camera.log_r0 / (1.15 ** ev.y),
                                                 0.02 * g.level.a_in), 0.5 * g.level.edge)
        return True

    def _key(self, ev) -> bool:
        g = self.game
        k = ev.key
        shift = bool(ev.mod & pygame.KMOD_SHIFT)
        fine = 0.1 if shift else 1.0
        if k == pygame.K_ESCAPE:
            if self.show_help:
                self.show_help = False
                return True
            return False
        if k == pygame.K_h or k == pygame.K_F1:
            self.show_help = not self.show_help
        elif k == pygame.K_p:
            self.paused = not self.paused
        elif g.state == "over":
            if k in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_r):
                self.seed = None
                self.new_game()
        elif k in (pygame.K_1, pygame.K_2, pygame.K_3):
            g.select(k - pygame.K_1)
            self._clamp_speed()
        elif g.state == "flight" and k == pygame.K_SPACE:
            g.ability(retro=shift)
        elif g.state == "aim" and k in (pygame.K_SPACE, pygame.K_RETURN, pygame.K_KP_ENTER):
            self._fire()
        elif g.state == "aim" and k == pygame.K_t and g.pending_fire is None:
            g.time_flows = not g.time_flows
        elif k in (pygame.K_COMMA, pygame.K_PERIOD) and g.pending_fire is None \
                and g.state in ("aim", "flight"):
            step = 1 if k == pygame.K_PERIOD else -1
            g.pace_i = min(max(g.pace_i + step, 0), len(PACE_CHOICES) - 1)
            g.time_flows = True
        elif self.aim is not None and g.state == "aim" and g.pending_fire is None:
            if k == pygame.K_LEFT:
                self.aim["phi"] += math.radians(0.2 * fine)
            elif k == pygame.K_RIGHT:
                self.aim["phi"] -= math.radians(0.2 * fine)
            elif k == pygame.K_UP:
                self.aim["speed"] *= 1.0 + 0.01 * fine
            elif k == pygame.K_DOWN:
                self.aim["speed"] /= 1.0 + 0.01 * fine
            elif k == pygame.K_a:
                self.aim["theta"] += math.radians(0.3 * fine)
                self.aim["phi"] += math.radians(0.3 * fine)
            elif k == pygame.K_d:
                self.aim["theta"] -= math.radians(0.3 * fine)
                self.aim["phi"] -= math.radians(0.3 * fine)
            self._clamp_speed()
        return True

    def _card_at(self, pos) -> Optional[int]:
        for i, r in enumerate(self.card_rects):
            if r is not None and r.collidepoint(pos):
                return i
        return None

    # ---------------------------------------------------------------- update

    def update(self, dt: float) -> None:
        g = self.game
        if self.paused:
            return
        fps_budget = max(0.002, 1.0 / 120.0 - self.draw_time)
        if g.state == "clear" and g.clear_timer - dt <= 0:
            self._busy(f"Generating star system {g.wave + 1}...")
        prev_level = g.level
        held_f = pygame.key.get_pressed()[pygame.K_f]
        g.update(dt, fast=bool(held_f), budget=fps_budget)
        if g.level is not prev_level:
            self._fit_camera()
            self.preview = self.preview_ready = None
        self._update_preview(fps_budget if FAST.enabled else max(0.004, fps_budget))

    # ------------------------------------------------------------------ draw

    def draw(self) -> None:
        g = self.game
        w, h = self.screen.get_size()
        self._draw_static()
        self._draw_trails()
        if g.state == "aim":
            self._draw_preview()
        self._draw_bodies()
        if g.state == "aim":
            self._draw_aim()
        self._draw_popups()
        self._draw_hud()
        self._draw_tray()
        self._draw_status()
        if self.show_help:
            self._panel(HELP_TEXT, (w // 2, h // 2), "center", title=True)
        if g.state == "over":
            self._draw_game_over()
        pygame.display.flip()

    def _draw_static(self) -> None:
        """Starfield, distance rings, the edge and the worlds' safe orbits.

        None of these move during a turn, so they are drawn once into an
        image and re-used every frame until the view or the system changes.
        """
        size = self.screen.get_size()
        g = self.game
        key = (size, self.camera.log_r0, self.camera.log_edge, id(g.level),
               tuple((b.a0, b.e0, b.varpi0) for b in g.world.bodies if b.kind == "world"))
        if getattr(self, "_static_key", None) != key:
            screen = self.screen
            self._static = pygame.Surface(size)
            self.screen = self._static                 # draw into the cache
            try:
                self._draw_background()
                self._draw_rings()
                self._draw_world_orbits()
            finally:
                self.screen = screen
            self._static_key = key
        self.screen.blit(self._static, (0, 0))

    def _draw_background(self) -> None:
        size = self.screen.get_size()
        if self.starfield is None or self.starfield.get_size() != size:
            surf = pygame.Surface(size)
            surf.fill(UI_BG)
            rng = random.Random(7)
            for _ in range(size[0] * size[1] // 2600):
                b = rng.randint(40, 170)
                surf.set_at((rng.randrange(size[0]), rng.randrange(size[1])), (b, b, int(b * 1.1) if b < 230 else b))
            self.starfield = surf
        self.screen.blit(self.starfield, (0, 0))

    def _circle_px(self, r_world: float) -> float:
        A = self.camera.log_px_per_decade(self.screen.get_size())
        return A * math.log10(1.0 + r_world / self.camera.log_r0)

    def _draw_rings(self) -> None:
        """Distance rings (log view) and the table edge."""
        w, h = self.screen.get_size()
        c = (w // 2, h // 2)
        last = -1e9
        for d in [1e7, 1e8, 1e9, 1e10, 0.1 * AU, 0.3 * AU, AU, 3 * AU, 10 * AU]:
            rs = self._circle_px(d)
            if rs < 18 * self.ui or rs - last < 26 * self.ui or rs > self._circle_px(self.game.level.edge) * 0.97:
                continue
            last = rs
            pygame.draw.circle(self.screen, (30, 34, 56), c, int(rs), 1)
            lab = self.label(ss.format_distance(d), (80, 90, 120))
            self.screen.blit(lab, (c[0] + rs * 0.7071 + 3, c[1] - rs * 0.7071 - lab.get_height()))
        # The edge: dashed ring.
        re = self._circle_px(LAUNCH_RADIUS * self.game.level.edge)
        n = 120
        for k in range(0, n, 2):
            a0, a1 = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
            pygame.draw.line(self.screen, (120, 105, 60),
                             (c[0] + re * math.cos(a0), c[1] - re * math.sin(a0)),
                             (c[0] + re * math.cos(a1), c[1] - re * math.sin(a1)), max(1, self.px(1.5)))

    def _draw_world_orbits(self) -> None:
        """Each world's original orbit, dashed green: the 'safe' orbit."""
        for b in self.game.world.bodies:
            if b.kind != "world" or b.a0 <= 0:
                continue
            nu = np.linspace(0, 2 * math.pi, 121)
            p = b.a0 * (1 - b.e0 ** 2) / (1 + b.e0 * np.cos(nu))
            ang = nu + b.varpi0
            pts = self.to_screen(np.stack([p * np.cos(ang), p * np.sin(ang)], axis=1))
            for k in range(0, 120, 3):
                pygame.draw.line(self.screen, (50, 120, 80), pts[k].tolist(), pts[k + 1].tolist(), 1)

    def _polyline(self, rel_pts: np.ndarray, color, width: int = 1, dashed: bool = False) -> None:
        if len(rel_pts) < 2:
            return
        w, h = self.screen.get_size()
        scr = self.to_screen(rel_pts)
        ok = (np.abs(scr[:, 0] - w / 2) < 3 * w) & (np.abs(scr[:, 1] - h / 2) < 3 * h)
        if not ok.all():
            scr = scr[ok]
            if len(scr) < 2:
                return
        if dashed:
            for k in range(0, len(scr) - 1, 2):
                pygame.draw.line(self.screen, color, scr[k].tolist(), scr[k + 1].tolist(), width)
        elif width > 1:
            pygame.draw.lines(self.screen, color, False, scr.tolist(), width)
        else:
            pygame.draw.aalines(self.screen, color, False, scr.tolist())

    def _rel_positions(self) -> np.ndarray:
        sim = self.game.world.sim
        return sim.pos - sim.pos[0]

    def _draw_trails(self) -> None:
        rel = self._rel_positions()
        for i, b in enumerate(self.game.world.bodies):
            if i == 0 or not b.trail:
                continue
            pts = np.vstack([np.array(b.trail), rel[i]])
            if b.kind == "shot":
                color, width = b.color, self.px(2)
            else:
                f = 0.35 if b.kind == "debris" else 0.45
                color, width = tuple(int(c * f) for c in b.color), 1
            self._polyline(pts, color, width)

    def _draw_bodies(self) -> None:
        g = self.game
        rel = self._rel_positions()
        scr = self.to_screen(rel)
        w, h = self.screen.get_size()
        for i, b in enumerate(g.world.bodies):
            x, y = scr[i]
            r = self.body_px(b)
            if abs(x - w / 2) > w or abs(y - h / 2) > h:
                continue
            ix, iy, ir = int(x), int(y), max(1, int(r))
            if b.kind == "star":
                glow = self._glow(ir, b.color)
                self.screen.blit(glow, (ix - glow.get_width() // 2, iy - glow.get_height() // 2))
            elif b.kind == "debris" and b.sub == "comet":
                # A tail pointing away from the star.
                d = np.array([x - w / 2, y - h / 2])
                n = float(np.hypot(*d))
                if n > 0:
                    tail = (x + d[0] / n * 4 * ir, y + d[1] / n * 4 * ir)
                    pygame.draw.line(self.screen, (90, 130, 160), (ix, iy), tail, max(1, ir // 2))
            elif b.kind == "shot":
                pygame.draw.circle(self.screen, tuple(c // 3 for c in b.color), (ix, iy),
                                   ir + self.px(5), self.px(2))
            pygame.draw.circle(self.screen, b.color, (ix, iy), ir)
            if b.kind == "debris":
                pygame.draw.circle(self.screen, (110, 105, 100) if b.sub != "stray" else UI_RED,
                                   (ix, iy), ir + self.px(3), 1)
            if b.kind == "world":
                self._health_ring(ix, iy, ir + self.px(5), b.health)

    def _glow(self, radius: int, color) -> "pygame.Surface":
        key = (radius, color)
        if key not in self.glow:
            size = radius * 6
            surf = pygame.Surface((size, size), pygame.SRCALPHA)
            for k in range(12, 0, -1):
                rr = radius + 2 * radius * k / 12
                alpha = int(4 + 60 * (1 - k / 12) ** 1.5)
                pygame.draw.circle(surf, (*color, alpha), (size // 2, size // 2), int(rr))
            self.glow[key] = surf
        return self.glow[key]

    def _health_ring(self, x: int, y: int, r: int, health: float) -> None:
        """A ring of 24 segments, green -> red, showing a world's health."""
        segs = 24
        on = int(round(segs * health / 100.0))
        col = UI_GREEN if health > 60 else ((255, 200, 90) if health > 30 else UI_RED)
        for k in range(segs):
            a0 = math.pi / 2 - 2 * math.pi * k / segs
            a1 = a0 - 2 * math.pi * 0.8 / segs
            c = col if k < on else (60, 50, 50)
            pygame.draw.line(self.screen, c, (x + r * math.cos(a0), y - r * math.sin(a0)),
                             (x + r * math.cos(a1), y - r * math.sin(a1)), self.px(2))

    def _draw_aim(self) -> None:
        g = self.game
        if self.aim is None or g.card is None:
            return
        p0 = self.launch_px(self.aim["theta"])
        u = self._screen_dir(self.aim["theta"], self.aim["phi"])
        length = max(self._drag_from_speed(self.aim["speed"]), 20 * self.ui)
        tip = p0 + u * length
        col = g.card.shot.color
        pygame.draw.circle(self.screen, col, p0.astype(int).tolist(), self.px(6), self.px(2))
        pygame.draw.line(self.screen, col, p0.tolist(), tip.tolist(), self.px(2))
        for da in (2.6, -2.6):
            c, s = math.cos(da), math.sin(da)
            v = np.array([u[0] * c - u[1] * s, u[0] * s + u[1] * c]) * self.px(10)
            pygame.draw.line(self.screen, col, tip.tolist(), (tip + v).tolist(), self.px(2))
        kms = self.aim["speed"] / 1000.0
        lab = self.label(f"{kms:,.1f} km/s", col, self.font)
        self.screen.blit(lab, (tip[0] + self.px(8), tip[1] + self.px(4)))

    def _draw_preview(self) -> None:
        pv = self.shown_preview()
        if pv is None or len(pv.path) < 2:
            return
        col = tuple(min(255, int(c * 0.9)) for c in pv.shot.color)
        self._polyline(np.array(pv.path), col, max(1, self.px(1.5)), dashed=True)
        end = self.to_screen(np.array(pv.path[-1]))
        if pv.done:
            text = pv.outcome or ("...continues past the preview" if pv.world.level.preview_fraction < 1
                                  else "still in the system")
        else:
            text = f"computing {pv.progress:.0%}"
        self.screen.blit(self.label(text, col), (end[0] + self.px(8), end[1] - self.px(8)))
        # Ghosts at the closest approaches, with the exact predicted outcome.
        outcomes = pv.outcomes() if (pv.done or not FAST.enabled) else {}
        shown = []
        for b, (kind, val) in outcomes.items():
            if b not in pv.closest:
                continue
            if kind == "rock" and abs(val) < 0.05:
                continue
            if kind == "world" and val < 0.5:
                continue
            shown.append((b, kind, val))
        for b, kind, val in shown[:10]:
            dmin, _, pb, ps = pv.closest[b]
            sb, sp = self.to_screen(pb), self.to_screen(ps)
            if kind == "rock":
                txt = f"+{val:.0%} to escape" if val > 0 else f"slowed {-val:.0%}"
                color = UI_GOLD if val >= 0.5 else ((200, 200, 140) if val > 0 else (140, 200, 230))
            elif kind == "cleared":
                txt, color = f"{val}!", (255, 240, 120)
            elif kind == "lost":
                txt, color = f"{val}!  GAME OVER", (255, 70, 60)
            else:
                txt, color = f"-{val:.0f} health", UI_RED
            pygame.draw.line(self.screen, tuple(c // 2 for c in color), sb.tolist(), sp.tolist(), 1)
            pygame.draw.circle(self.screen, color, sb.astype(int).tolist(),
                               int(self.body_px(b)) + self.px(4), 1)
            self.screen.blit(self.label(txt, color), (sb[0] + self.px(10), sb[1] + self.px(2)))

    def _draw_popups(self) -> None:
        now = time.monotonic()
        w, h = self.screen.get_size()
        y_big = h * 0.32
        for p in self.game.popups:
            age = now - p.born
            life = 3.0 if p.big else 1.8
            fade = max(0.0, 1.0 - age / life)
            color = tuple(int(c * (0.35 + 0.65 * fade)) for c in p.color)
            if p.pos is None:
                lab = self.label(p.text, color, self.font_big)
                self.screen.blit(lab, lab.get_rect(center=(w // 2, int(y_big))))
                y_big += lab.get_height() + self.px(6)
            else:
                s = self.to_screen(p.pos)
                lab = self.label(p.text, color, self.font if p.big else self.font_small)
                self.screen.blit(lab, lab.get_rect(midbottom=(int(s[0]), int(s[1] - self.px(14) - age * self.px(22)))))

    def _panel(self, lines, pos, anchor="topleft", title=False, font=None):
        font = font or self.font
        items = [(l, UI_TEXT) if isinstance(l, str) else l for l in lines]
        if title and items:
            items[0] = (items[0][0], UI_GOLD)
        surfs = [self.label(t, c, font) if t else self.label(" ", c, font) for t, c in items]
        pad, lh = self.px(10), font.get_linesize()
        width = max(s.get_width() for s in surfs) + 2 * pad
        rect = pygame.Rect(0, 0, width, lh * len(surfs) + 2 * pad)
        setattr(rect, anchor, pos)
        bg = pygame.Surface(rect.size, pygame.SRCALPHA)
        pygame.draw.rect(bg, (12, 14, 30, 205), bg.get_rect(), border_radius=self.px(8))
        pygame.draw.rect(bg, (70, 80, 120, 220), bg.get_rect(), 1, border_radius=self.px(8))
        self.screen.blit(bg, rect)
        for k, s in enumerate(surfs):
            self.screen.blit(s, (rect.x + pad, rect.y + pad + k * lh))
        return rect

    def _draw_hud(self) -> None:
        g = self.game
        x, y = self.px(14), self.px(10)
        self.screen.blit(self.label(f"{g.score:,}", UI_GOLD, self.font_huge), (x, y))
        y += self.font_huge.get_linesize()
        streak = f"   streak x{1 + STREAK_BONUS * min(g.streak, STREAK_MAX):.2f}" if g.streak else ""
        self.screen.blit(self.label(f"best {max(g.best, g.score):,}{streak}", UI_DIM, self.font), (x, y))
        y += self.font.get_linesize() + self.px(4)
        self.screen.blit(self.label(f"Wave {g.wave}  -  {g.level.name}", UI_TEXT, self.font), (x, y))
        y += self.font.get_linesize() + self.px(6)
        # Debris meter.
        n = g.world.count("debris")
        bar_w, bar_h = self.px(200), self.px(10)
        self.screen.blit(self.label(f"Debris {n} / {DEBRIS_CAP}", UI_TEXT), (x, y))
        y += self.font_small.get_linesize()
        pygame.draw.rect(self.screen, (40, 44, 70), pygame.Rect(x, y, bar_w, bar_h), border_radius=self.px(3))
        frac = min(1.0, n / DEBRIS_CAP)
        col = UI_GREEN if frac < 0.5 else ((255, 200, 90) if frac < 0.8 else UI_RED)
        pygame.draw.rect(self.screen, col, pygame.Rect(x, y, max(1, int(bar_w * frac)), bar_h),
                         border_radius=self.px(3))
        y += bar_h + self.px(8)
        for b in g.world.bodies:
            if b.kind != "world":
                continue
            self.screen.blit(self.label(f"{b.name}  {b.health:.0f}%", b.color), (x, y))
            y += self.font_small.get_linesize()
        # Physics engine note, bottom-left.
        w, h = self.screen.get_size()
        note = "physics: compiled (numba)" if FAST.enabled else "physics: numpy (pip install numba = faster)"
        self.screen.blit(self.label(note + f"   {self.clock.get_fps():.0f} fps", (90, 96, 120)),
                         (self.px(12), h - self.px(22)))

    def _draw_tray(self) -> None:
        g = self.game
        w, h = self.screen.get_size()
        cw, ch, gap = self.px(190), self.px(84), self.px(10)
        x0 = (w - (3 * cw + 2 * gap)) // 2
        y0 = h - ch - self.px(14)
        self.card_rects = []
        for i, card in enumerate(g.tray):
            r = pygame.Rect(x0 + i * (cw + gap), y0, cw, ch)
            self.card_rects.append(None if card.used else r)
            if card.used:
                pygame.draw.rect(self.screen, (24, 26, 40), r, 1, border_radius=self.px(8))
                continue
            sel = i == g.selected and g.state in ("aim", "flight")
            pygame.draw.rect(self.screen, (34, 38, 64) if sel else (18, 20, 36), r, border_radius=self.px(8))
            pygame.draw.rect(self.screen, card.shot.color if sel else (70, 80, 120), r,
                             self.px(2) if sel else 1, border_radius=self.px(8))
            st = card.shot
            m = st.mass(g.level.star_mass)
            mass = (f"{m / M_SUN:.2f} Suns" if m > 0.05 * M_SUN else f"{m / M_JUPITER:.1f} Jupiters"
                    if m > 0.05 * M_JUPITER else f"{m / M_EARTH:.0f} Earths")
            pygame.draw.circle(self.screen, st.color, (r.x + self.px(18), r.y + self.px(20)), self.px(8))
            self.screen.blit(self.label(f"{i + 1}  {st.name}", UI_TEXT, self.font), (r.x + self.px(32), r.y + self.px(10)))
            self.screen.blit(self.label(f"x{st.mult:g}", UI_GOLD, self.font), (r.right - self.px(36), r.y + self.px(10)))
            self.screen.blit(self.label(mass, UI_DIM), (r.x + self.px(12), r.y + self.px(36)))
            self.screen.blit(self.label(st.blurb, UI_DIM), (r.x + self.px(12), r.y + self.px(56)))

    def _draw_status(self) -> None:
        g = self.game
        w, _ = self.screen.get_size()
        if self.paused:
            text, col = "PAUSED  (P)", UI_GOLD
        elif g.state == "aim":
            pace = (f"pace x{PACE_CHOICES[g.pace_i]:g}  (T freeze, , . pace)" if g.time_flows
                    else "time FROZEN  (T to resume)")
            if g.pending_fire is not None:
                text, col = "Launching...", UI_GOLD
            elif self.aim is None:
                text, col = f"Click near the ring and drag to aim (longer = faster)   -   {pace}", UI_TEXT
            else:
                text, col = (f"SPACE fire   -   arrows / wheel / A D fine-tune (SHIFT finer)   -   "
                             f"{pace}"), UI_TEXT
        elif g.state == "flight":
            ab = next((b.shot.ability for b in g.shots if b.shot and b.shot.ability and not b.ability_used
                       and b in g.world.bodies), None)
            extra = {"split": "   SPACE: split!", "burn": "   SPACE: burn   SHIFT+SPACE: brake"}.get(ab, "")
            text, col = (f"In flight - pace x{PACE_CHOICES[g.pace_i]:g} (, .)   hold F to "
                         f"fast-forward{extra}"), UI_GOLD
        elif g.state == "clear":
            text, col = "System clean!", UI_GREEN
        else:
            text, col = "", UI_TEXT
        if text:
            lab = self.label(text, col, self.font)
            self.screen.blit(lab, lab.get_rect(midtop=(w // 2, self.px(12))))

    def _draw_game_over(self) -> None:
        g = self.game
        w, h = self.screen.get_size()
        lines = [("GAME OVER", UI_RED), "", g.over_reason, "",
                 (f"Score  {g.score:,}", UI_GOLD), f"Best   {g.best:,}",
                 f"Reached wave {g.wave}", "", ("Enter: play again     Esc: quit", UI_DIM)]
        self._panel(lines, (w // 2, h // 2), "center", font=self.font)

    # ------------------------------------------------------------------- loop

    def run(self, max_frames: int = 0) -> None:
        frames = 0
        running = True
        while running:
            dt = min(self.clock.tick(ss.TARGET_FPS) / 1000.0, 0.1)
            running = self.handle_events()
            self.update(dt)
            t0 = time.perf_counter()
            self.draw()
            self.draw_time += 0.1 * ((time.perf_counter() - t0) - self.draw_time)
            frames += 1
            if max_frames and frames >= max_frames:
                break
        pygame.quit()


# =============================================================================
# Headless self-test and entry point
# =============================================================================

def run_selftest(jit: bool = True) -> int:
    """Check the generator, the exact preview and the rules without a window."""
    init_fast_physics(jit)
    print("Physics engine:", FAST.reason)
    checks = []
    rng = random.Random(12345)
    t = time.perf_counter()
    levels = [make_level(w, rng) for w in (1, 3, 6)]
    gen_s = (time.perf_counter() - t) / 3
    ok = all(lv.attempts < 40 for lv in levels)
    checks.append(("Generator finds stable systems", ok,
                   f"{[lv.attempts for lv in levels]} attempts, {gen_s:.1f} s each"))

    # The preview must predict the flight exactly.
    game = Game(seed=777)
    w = game.world
    rock = next(b for b in w.bodies if b.kind == "debris")
    i = w.index_of(rock)
    target = w.sim.pos[i] - w.sim.pos[0]
    theta = 0.5
    start = game.level.edge * LAUNCH_RADIUS * np.array([math.cos(theta), math.sin(theta)])
    phi = math.atan2(*(target - start)[::-1])
    speed = 1.3 * game.speed_range(game.card.shot)[0]
    pv = game.preview(theta, phi, speed)
    while not pv.done:
        pv.step(math.inf)
    end_t = pv.world.sim.t
    snap = {b: pv.world.sim.pos[pv.world.index_of(b)].copy() for b in pv.world.bodies
            if b in game.world.bodies}
    game.fire(theta, phi, speed)
    # Advance the real flight to the preview's end time.  (The extra second
    # absorbs floating-point rounding in the time bookkeeping; it is far
    # less than one step, so it can't add a step.)
    game.world.advance(end_t - game.world.sim.t - game.world.debt + 1.0)
    diffs = [float(np.hypot(*(game.world.sim.pos[game.world.index_of(b)] - p)))
             for b, p in snap.items() if b in game.world.bodies]
    exact = game.world.sim.t == end_t and max(diffs) == 0.0
    checks.append(("Preview = flight, bit for bit", exact,
                   f"max difference {max(diffs):.1e} m over {len(diffs)} bodies"))

    # Time flows while aiming: preview from a launch moment ahead, fire,
    # let the frames run, and the flight must still match bit for bit.
    game = Game(seed=778)
    for _ in range(30):                       # planets moving while we "think"
        game.update(1 / 60)
    w = game.world
    rock = next(b for b in w.bodies if b.kind == "debris")
    target = w.sim.pos[w.index_of(rock)] - w.sim.pos[0]
    start = game.level.edge * LAUNCH_RADIUS * np.array([math.cos(theta), math.sin(theta)])
    phi = math.atan2(*(target - start)[::-1])
    t_before = w.sim.t
    base = game.launch_base(0.5)
    pv = game.preview(theta, phi, speed, base=base)
    while not pv.done:
        pv.step(math.inf)
    end_t = pv.world.sim.t
    snap = {b: pv.world.sim.pos[pv.world.index_of(b)].copy() for b in pv.world.bodies
            if b in game.world.bodies}
    game.request_fire(theta, phi, speed, pv.launch_t)
    frames = 0
    while game.state == "aim" and frames < 1000:
        game.update(1 / 60)
        frames += 1
    launched_at = game.world.sim.t
    game.world.advance(end_t - game.world.sim.t - game.world.debt + 1.0)
    diffs = [float(np.hypot(*(game.world.sim.pos[game.world.index_of(b)] - p)))
             for b, p in snap.items() if b in game.world.bodies]
    ok = (launched_at == pv.launch_t and launched_at > t_before
          and game.world.sim.t == end_t and max(diffs) == 0.0)
    checks.append(("Exact while time flows", ok,
                   f"launched {frames} frames later, on the moment: {launched_at == pv.launch_t}; "
                   f"max difference {max(diffs):.1e} m"))

    # Splitting conserves momentum; a full turn completes.
    game = Game(seed=4242)
    game.tray[game.selected] = Card(SHOT_TYPES["split"])
    game.fire(1.0, 1.0 + math.pi, 1.5 * game.speed_range(SHOT_TYPES["split"])[0])
    game.world.advance(0.05 * game.level.turn_length)
    p_before = game.world.sim.total_momentum()
    scale = float(np.sum(game.world.sim.m * np.hypot(*game.world.sim.vel.T)))
    game.ability()
    p_after = game.world.sim.total_momentum()
    err = float(np.hypot(*(p_after - p_before))) / scale
    checks.append(("Splitter conserves momentum", err < 1e-12 and len(game.shots) == 3,
                   f"{len(game.shots)} pieces, momentum change {err:.1e}"))
    frames = 0
    while game.state == "flight" and frames < 20000:
        game.update(1 / 60)
        frames += 1
    checks.append(("A turn plays out", game.state in ("aim", "clear", "over"),
                   f"state '{game.state}' after {frames} frames"))

    all_ok = True
    for name, passed, detail in checks:
        all_ok &= passed
        print(f"  [{'PASS' if passed else 'FAIL'}] {name:34s} {detail}")
    print("\nAll checks passed." if all_ok else "\nSome checks FAILED.")
    return 0 if all_ok else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Gravity Billiards - an endless physics game.")
    ap.add_argument("--seed", type=int, default=None, help="play a specific run of star systems")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=800)
    ap.add_argument("--ui-scale", type=float, default=None)
    ap.add_argument("--no-jit", action="store_true", help="don't use numba")
    ap.add_argument("--selftest", action="store_true", help="headless checks, no window")
    ap.add_argument("--frames", type=int, default=0, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.selftest:
        return run_selftest(jit=not args.no_jit)
    if pygame is None:
        print("pygame is not installed:  pip install pygame numpy")
        return 1
    app = GameApp(args.width, args.height, seed=args.seed, ui_scale=args.ui_scale,
                  jit=not args.no_jit)
    app.run(max_frames=args.frames)
    return 0


if __name__ == "__main__":
    sys.exit(main())