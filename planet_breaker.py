#!/usr/bin/env python3
r"""
PLANET BREAKER
==============
A planet-shooting game on real Newtonian physics.

You run a mass driver on Earth - or a launch station anywhere in the solar
system.  Each level names a target - the Moon, Mars, Mercury, Venus,
Jupiter, Saturn, Uranus, Neptune or Pluto - and you get five shots to
destroy it or knock it out of its orbit.  You choose everything yourself,
to any precision you like: the launch site, the shot's MASS, its launch
SPEED and DIRECTION, and the launch DATE.  Gravity does the rest.  There is
no auto-aim and no "this will hit" indicator: the tracking line shows the
first part of the flight, and after each shot a miss report tells you how
far off you were and on which side.

    pip install pygame numpy
    python planet_breaker.py               # play
    python planet_breaker.py --selftest    # headless physics checks
    python planet_breaker.py --ui-scale 1.25 --fullscreen

Requires Python 3.8+, pygame 2 (or pygame-ce) and numpy.


HOW A PLANET BREAKS
-------------------
A collision releases the kinetic energy of the two bodies in their
centre-of-mass frame:

        E = 1/2 * mu * v^2          mu = m M / (m + M)   (reduced mass)

where v is the speed of the shot RELATIVE TO THE PLANET at contact.  The
planet is destroyed when E exceeds its gravitational binding energy - the
energy needed to scatter all of its material to infinity:

        U = 3 G M^2 / (5 R)         Earth 2.2e32 J, Jupiter 2.1e36 J

If E < U the planet survives, damaged (see WHAT A HIT DOES).

Hitboxes.  Real planets are tiny targets, so every body except the Sun and
Earth counts as hit when a shot comes within 15 of its radii.  The impact
speed is still worked out at the real surface (energy conservation:
v_surface^2 = v_entry^2 + 2 G (M + m) (1/R - 1/r_entry)).

Launch stations sit on circular orbits around the Sun; a shot's speed is
measured relative to its launch site.  A station may not be closer to the
target than 4 hitbox radii (the red no-launch zone).

Every shot is fired from the same moment.  After a shot that doesn't win,
time rewinds to your launch moment and every orbit is restored; only the
damage (and anything destroyed) stays.  Earlier shots stay on the map.


SCORING
-------
        score = 1000 * (U / E_spent)^(1/3)

E_spent is the launch kinetic energy (1/2 m v^2) of EVERY shot you fired on
the level, so misses and softening-up shots count.  Lighter and slower
shots score more; let physics supply the energy - the Sun's pull, the
target's own motion, its gravity, a good launch window.  Launch speeds
below 1 km/s count as 1 km/s.


WHAT A HIT DOES
---------------
Each body has an integrity (HP) bar: 100% = it takes the full binding
energy U to shatter it.

  * DEAD-ON hit - the shot really strikes the planet.  If the impact energy
    beats the remaining integrity x U, it shatters.  Otherwise it swallows
    the shot (momentum and mass are conserved, so its orbit shifts) and
    loses E/U of its integrity.
  * HITBOX - the target's hitbox is huge on purpose: 4% of the size of
    its orbit (at least 60 of its radii; Mars: 0.06 AU).  Other planets
    keep 15 radii.  The inner 12% is the BULLSEYE.
  * BULLSEYE - counts like a dead-on hit (no swallowing, it's not touching).
  * GRAZE - the shot enters the outer hitbox but its path swings past.
    From the entry point the encounter is a two-body hyperbola, so the game
    knows exactly how close it gets (q) and how hard the flyby pulls the
    planet: the relative velocity turns by the deflection angle, and the
    planet's velocity changes by  -m/(M+m) * v_inf * (u_out - u_in).  If
    that knocks the planet out of orbit, you win; otherwise the planet
    loses  min(E/U, 1) * f  of its integrity, f going from 0.8 next to
    the bullseye down to 0.2 at the edge of the hitbox.
  * KNOCK-OUT - the shot pulls on every body it passes; that tug, a graze or
    an absorbed shot that changes a planet's orbit size by more than 20%
    (or its eccentricity past 0.5), or unbinds it, knocks it out of orbit.
    A knocked-out target is a win, shown with its old and new orbits.

Masses, speeds and energies are shown in familiar terms (Moons, Earths,
Jupiters; rifle bullets, the ISS, Earth's orbital speed; dinosaur-killer
impacts, the Sun's output) - never in kilograms or km/s.


THE PHYSICS MODEL
-----------------
  * The planets, the Moon and Pluto move on Keplerian orbits whose
    elements come from JPL's "Approximate Positions of the Planets"
    (E. M. Standish), including the slow secular drift of each element.
    The game starts on 2026-11-01 with every body where it really is
    (projected onto the ecliptic plane: this is a 2-D game).
  * Your shot is integrated through the gravity of the Sun, all eight
    planets, the Moon and Pluto with an adaptive Dormand-Prince 5(4)
    Runge-Kutta integrator (relative tolerance 1e-10).  Gravity assists,
    capture and slingshots all happen for real.
  * Each body pulls with G (M + m), the exact two-body relative motion,
    so heavy shots behave correctly near what they hit.
  * Step sizes are limited near every body the shot approaches, and every
    step is checked with a swept-sphere test, so even a shot at hundreds
    of km/s cannot pass through a planet between steps.
  * The flight you watch is exactly the trajectory that was predicted:
    the same integration, replayed.
  * Simplifications: 2-D; planets do not perturb each other beyond the
    published element drift; your shot's pull on a planet is included in
    the collision and in the momentum of an absorbed shot, but planets are
    not knocked around by near-misses.


CONTROLS (also on the in-game help screen, H)
--------
  Mouse wheel             zoom at cursor          drag map    pan
  Click on the map        aim the shot at that point
  E / P                   launch from Earth / place a station (then click)
  Click a value box       type an exact speed, mass, direction or date:
                          '2' (unit shown), '3 mars', '1.5 x iss', '+90'
                          (Enter accepts, Esc cancels, Tab moves on)
  Left / Right            rotate aim  (Shift fine, Ctrl finer, both finest)
  Up / Down               launch speed (Shift fine, Ctrl coarse)
  PgUp / PgDn             shot mass   (Shift fine)
  [ / ]                   launch date -1 / +1 day (Shift: 30 days)
  hold W                  wait (time runs until you let go)
  Space / Enter           FIRE
  1 / 2 / 3               view: overview / launch site / target
  During the flight:      hold Space to speed up, S to skip
  Esc                     pause menu          F11  fullscreen
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import pygame
except ImportError:  # pragma: no cover - handled in main()
    pygame = None


# =============================================================================
# Physical constants
# =============================================================================

G = 6.67430e-11                 # m^3 kg^-1 s^-2
AU = 1.495978707e11             # m
DAY = 86_400.0                  # s
YEAR = 365.25 * DAY
CENTURY = 36_525.0 * DAY
C_LIGHT = 299_792_458.0

J2000 = datetime(2000, 1, 1, 12, 0, 0)          # t = 0 of the ephemeris
GAME_EPOCH = datetime(2026, 11, 1, 0, 0, 0)     # every level starts here
LAUNCH_ALTITUDE = 200e3                         # mass driver muzzle height [m]


def date_to_t(d: datetime) -> float:
    return (d - J2000).total_seconds()


def t_to_date(t: float) -> datetime:
    return J2000 + timedelta(seconds=float(t))


EPOCH_T = date_to_t(GAME_EPOCH)


# =============================================================================
# Bodies
# =============================================================================

SUN, MERCURY, VENUS, EARTH, MOON, MARS, JUPITER, SATURN, URANUS, NEPTUNE, PLUTO = range(11)
N_BODIES = 11


@dataclass(frozen=True)
class BodyInfo:
    name: str
    mass: float          # kg
    radius: float        # m (mean)
    color: Tuple[int, int, int]
    parent: int          # index of the body it orbits; -1 for the Sun


BODIES: List[BodyInfo] = [
    BodyInfo("Sun",     1.98847e30, 6.9570e8, (255, 206, 92),  -1),
    BodyInfo("Mercury", 3.3011e23,  2.4397e6, (178, 170, 162), SUN),
    BodyInfo("Venus",   4.8675e24,  6.0518e6, (236, 205, 146), SUN),
    BodyInfo("Earth",   5.97217e24, 6.3710e6, (86, 146, 255),  SUN),
    BodyInfo("Moon",    7.342e22,   1.7374e6, (206, 206, 212), EARTH),
    BodyInfo("Mars",    6.4171e23,  3.3895e6, (228, 108, 66),  SUN),
    BodyInfo("Jupiter", 1.89819e27, 6.9911e7, (222, 184, 142), SUN),
    BodyInfo("Saturn",  5.6834e26,  5.8232e7, (236, 214, 155), SUN),
    BodyInfo("Uranus",  8.6810e25,  2.5362e7, (150, 224, 232), SUN),
    BodyInfo("Neptune", 1.02413e26, 2.4622e7, (92, 124, 248),  SUN),
    BodyInfo("Pluto",   1.303e22,   1.1883e6, (206, 176, 146), SUN),
]

# Keplerian elements and their rates per Julian century, J2000 ecliptic,
# from JPL "Keplerian Elements for Approximate Positions of the Major
# Planets", Table 1 (valid 1800-2050):
#   a [AU], a_dot, e, e_dot, L [deg], L_dot, longitude of perihelion [deg], rate
_STANDISH = [
    ("Mercury", 0.38709927, 0.00000037, 0.20563593, 0.00001906,
     252.25032350, 149472.67411175, 77.45779628, 0.16047689),
    ("Venus", 0.72333566, 0.00000390, 0.00677672, -0.00004107,
     181.97909950, 58517.81538729, 131.60246718, 0.00268329),
    ("EM-bary", 1.00000261, 0.00000562, 0.01671123, -0.00004392,
     100.46457166, 35999.37244981, 102.93768193, 0.32327364),
    ("Mars", 1.52371034, 0.00001847, 0.09339410, 0.00007882,
     -4.55343205, 19140.30268499, -23.94362959, 0.44441088),
    ("Jupiter", 5.20288700, -0.00011607, 0.04838624, -0.00013253,
     34.39644051, 3034.74612775, 14.72847983, 0.21252668),
    ("Saturn", 9.53667594, -0.00125060, 0.05386179, -0.00050991,
     49.95424423, 1222.49362201, 92.59887831, -0.41897216),
    ("Uranus", 19.18916464, -0.00196176, 0.04725744, -0.00004397,
     313.23810451, 428.48202785, 170.95427630, 0.40805281),
    ("Neptune", 30.06992276, 0.00026291, 0.00859048, 0.00005105,
     -55.12002969, 218.45945325, 44.96476227, -0.32241464),
    ("Pluto", 39.48211675, -0.00031596, 0.24882730, 0.00005170,
     238.92903833, 145.20780515, 224.06891629, -0.04062942),
    # The Moon relative to Earth: mean elements; the perigee advances once
    # every 8.85 years.
    ("Moon", 384_399e3 / AU, 0.0, 0.0549, 0.0,
     218.3165, 481267.8813, 83.3532, 4069.0137),
]
_EMB, _MOON_ORBIT = 2, 9
_HELIO_K = np.array([0, 1, 3, 4, 5, 6, 7, 8])           # orbit rows ...
_HELIO_BODIES = np.array([MERCURY, VENUS, MARS, JUPITER, SATURN, URANUS, NEPTUNE, PLUTO])
ORBIT_OF_BODY = {MERCURY: 0, VENUS: 1, MARS: 3, JUPITER: 4, SATURN: 5,
                 URANUS: 6, NEPTUNE: 7, PLUTO: 8, MOON: 9}


# Game rules layered on the physics.
HITBOX_RADII = 60.0             # hitbox: at least 60 radii of the body ...
HITBOX_ORBIT = 0.04             # ... or 4% of its orbit's size (not the Sun or Earth)
BULLSEYE = 0.12                 # the inner 12% of the hitbox counts as dead-on
OTHER_HITBOX = 15.0             # planets that are not the target: 15 radii
SCORE_MIN_SPEED = 1.0e3         # launch speeds below this score as if they were this
KNOCKOUT_DA = 0.20              # orbit size changed by more than 20%: knocked out of orbit
KNOCKOUT_E = 0.5                # ...or eccentricity pushed above 0.5, or unbound
GRAZE_MIN, GRAZE_MAX = 0.2, 0.8   # a hit in the outer hitbox deals this share of its energy:
                                  # GRAZE_MAX next to the bullseye, GRAZE_MIN at the edge


# Size of each body's orbit (around the Sun; the Moon's around Earth) [m]:
# hitboxes scale with it, so every target looks about the same size from
# its neighbourhood.
ORBIT_SIZE = {MERCURY: 0.38710 * AU, VENUS: 0.72333 * AU, MARS: 1.52371 * AU, JUPITER: 5.20289 * AU,
              SATURN: 9.53668 * AU, URANUS: 19.18916 * AU, NEPTUNE: 30.06992 * AU, PLUTO: 39.48212 * AU,
              MOON: 384_399e3}


def hitbox_radius(radius: float, body: int, is_target: bool = True) -> float:
    """Capture radius of a body.  The TARGET gets a huge one: 4% of its
    orbit's size (at least 60 of its own radii).  Other planets keep a
    modest OTHER_HITBOX radii, so they don't get in the way; the Sun and
    Earth keep their real size."""
    if body in (SUN, EARTH):
        return radius
    if not is_target:
        return OTHER_HITBOX * radius
    return max(HITBOX_RADII * radius, HITBOX_ORBIT * ORBIT_SIZE.get(body, 0.0))


def bullseye_radius(radius: float, body: int) -> float:
    """Inner part of the hitbox: a hit in here counts as dead-on."""
    return BULLSEYE * hitbox_radius(radius, body)


def no_launch_radius(radius: float, body: int) -> float:
    """Closest a launch station may be to the target: 4 hitbox radii."""
    return 4.0 * hitbox_radius(radius, body)


def binding_energy(mass: float, radius: float) -> float:
    """Gravitational binding energy of a uniform sphere, 3 G M^2 / (5 R) [J]."""
    return 0.6 * G * mass * mass / max(radius, 1.0)


def slug_radius(mass: float) -> float:
    """Radius of a shot: rock (3000 kg/m^3), or gas-giant density when huge."""
    rho = 3000.0 if mass < 3e26 else 1300.0
    return (3.0 * max(mass, 1.0) / (4.0 * math.pi * rho)) ** (1.0 / 3.0)


def shot_score(U: float, mass: float, speed: float) -> int:
    """Points for destroying a body of binding energy U: 1000 (U / E_launch)^(1/3).

    Launch speeds below SCORE_MIN_SPEED count as SCORE_MIN_SPEED, so a shot
    that is merely dropped does not score infinitely.
    """
    e_launch = 0.5 * max(mass, 1.0) * max(speed, SCORE_MIN_SPEED) ** 2
    return int(round(1000.0 * (U / e_launch) ** (1.0 / 3.0)))


def level_score(U: float, energy_spent: float) -> int:
    """Points for a win: 1000 x (target's binding energy / total launch
    energy of every shot you fired)^(1/3).  Misses and softening-up shots
    count, so careful, light shots pay."""
    return int(round(1000.0 * (U / max(energy_spent, 1.0)) ** (1.0 / 3.0)))


def collision_energy(m: float, M: float, v_rel: float) -> float:
    """Kinetic energy in the centre-of-mass frame, 1/2 (m M / (m + M)) v^2 [J]."""
    return 0.5 * (m * M / (m + M)) * v_rel * v_rel


def required_mass(M: float, R: float, v_rel: float, margin: float = 0.015) -> Optional[float]:
    """Smallest shot mass whose collision energy beats U(M, R) at relative speed v.

    Solves 1/2 (m M/(m+M)) v^2 = U (1 + margin)  ->  m = k M / (M - k) with
    k = 2 U (1 + margin) / v^2.  None if even an infinite mass would not do
    (the arrival is too slow).
    """
    if v_rel <= 0:
        return None
    k = 2.0 * binding_energy(M, R) * (1.0 + margin) / (v_rel * v_rel)
    if k >= 0.999 * M:
        return None
    return k * M / (M - k)


# =============================================================================
# Ephemeris: where every body is at time t
# =============================================================================

class Ephemeris:
    """Analytic positions and velocities of the Sun, planets, Moon and Pluto.

    Heliocentric ecliptic frame, metres and m/s, t in seconds since J2000.
    Each orbit is a Kepler ellipse with slowly drifting elements.  An orbit
    can be replaced at run time (set_orbit_from_state) when a body absorbs a
    shot and its momentum changes; bodies can also be destroyed (alive).
    """

    def __init__(self):
        self.mass = np.array([b.mass for b in BODIES], dtype=float)
        self.radius = np.array([b.radius for b in BODIES], dtype=float)
        self.alive = np.ones(N_BODIES, dtype=bool)
        self.hp = np.ones(N_BODIES)       # structural integrity, 1 = intact
        tab = np.array([row[1:] for row in _STANDISH], dtype=float)
        deg = math.pi / 180.0
        self.a0 = tab[:, 0] * AU
        self.adot = tab[:, 1] * AU / CENTURY
        self.e0 = tab[:, 2].copy()
        self.edot = tab[:, 3] / CENTURY
        self.L0 = tab[:, 4] * deg
        self.Ldot = tab[:, 5] * deg / CENTURY
        self.w0 = tab[:, 6] * deg
        self.wdot = tab[:, 7] * deg / CENTURY
        self.t0 = np.zeros(len(tab))
        self.dir = np.ones(len(tab))
        self.version = 0          # bumped whenever an orbit, mass or alive flag changes

    def copy(self) -> "Ephemeris":
        new = Ephemeris.__new__(Ephemeris)
        for k, v in self.__dict__.items():
            if k != "_table":
                setattr(new, k, v.copy() if isinstance(v, np.ndarray) else v)
        return new

    # ----------------------------------------------------------- core maths

    def _elements(self, t):
        t = np.asarray(t, dtype=float)
        dt = t[..., None] - self.t0
        a = self.a0 + self.adot * dt
        e = np.clip(self.e0 + self.edot * dt, 0.0, 0.97)
        w = self.w0 + self.wdot * dt
        L = self.L0 + self.Ldot * dt
        return a, e, w, L

    def _orbits(self, t, with_vel: bool):
        a, e, w, L = self._elements(t)
        M = np.remainder(L - w + math.pi, 2.0 * math.pi) - math.pi
        E = M + e * np.sin(M)
        for _ in range(5):                      # Newton on Kepler's equation
            E = E - (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
        cE, sE = np.cos(E), np.sin(E)
        q = np.sqrt(1.0 - e * e)
        xp = a * (cE - e)
        yp = a * q * sE
        c, s = np.cos(w), np.sin(w)
        x = c * xp - s * yp
        y_m = s * xp + c * yp                   # (mirrored frame for retrograde orbits)
        y = self.dir * y_m
        if not with_vel:
            return x, y, None, None
        n = self.Ldot - self.wdot               # mean motion
        k = a * n / (1.0 - e * cE)
        vxp, vyp = -k * sE, k * q * cE
        # The slow drift of a and e (Saturn's: ~0.3 m/s).
        g = sE / (1.0 - e * cE)                 # dE/de at fixed mean anomaly
        vxp = vxp + self.adot / a * xp + self.edot * a * (-sE * g - 1.0)
        vyp = vyp + self.adot / a * yp + self.edot * a * (-e / q * sE + q * cE * g)
        # Motion along the ellipse, plus the slow turning of the ellipse itself
        # (the Moon's perigee swings round once every 8.85 years: ~9 m/s).
        vx = c * vxp - s * vyp - self.wdot * y_m
        vy = self.dir * (s * vxp + c * vyp + self.wdot * x)
        return x, y, vx, vy

    def _assemble(self, x, y):
        out = np.zeros(x.shape[:-1] + (N_BODIES, 2))
        out[..., _HELIO_BODIES, 0] = x[..., _HELIO_K]
        out[..., _HELIO_BODIES, 1] = y[..., _HELIO_K]
        f = self.mass[MOON] / (self.mass[EARTH] + self.mass[MOON])
        out[..., EARTH, 0] = x[..., _EMB] - f * x[..., _MOON_ORBIT]
        out[..., EARTH, 1] = y[..., _EMB] - f * y[..., _MOON_ORBIT]
        out[..., MOON, 0] = x[..., _EMB] + (1.0 - f) * x[..., _MOON_ORBIT]
        out[..., MOON, 1] = y[..., _EMB] + (1.0 - f) * y[..., _MOON_ORBIT]
        return out

    def positions(self, t) -> np.ndarray:
        """Positions (..., 11, 2) at time t (scalar or array)."""
        x, y, _, _ = self._orbits(t, False)
        return self._assemble(x, y)

    def state(self, t) -> Tuple[np.ndarray, np.ndarray]:
        """(positions, velocities), each (..., 11, 2)."""
        x, y, vx, vy = self._orbits(t, True)
        return self._assemble(x, y), self._assemble(vx, vy)

    def orbit_polyline(self, body: int, t: float, n: int = 256) -> Optional[np.ndarray]:
        """Points of the osculating ellipse of `body` at time t (relative to its parent)."""
        return self.orbit_points(body, t, np.linspace(0.0, 2.0 * math.pi, n))

    def orbit_points(self, body: int, t: float, E: np.ndarray) -> Optional[np.ndarray]:
        """Points of the ellipse at eccentric anomalies E, with the elements
        of time t - so the curve passes exactly through the body at t."""
        k = _EMB if body == EARTH else ORBIT_OF_BODY.get(body)
        if k is None:
            return None
        a, e, w, _ = (v[k] for v in self._elements(t))
        xp = a * (np.cos(E) - e)
        yp = a * math.sqrt(1.0 - e * e) * np.sin(E)
        c, s = math.cos(w), math.sin(w)
        return np.stack([c * xp - s * yp, self.dir[k] * (s * xp + c * yp)], axis=1)

    # ------------------------------------------------------------ changes

    def set_orbit_from_state(self, body: int, t: float, r_rel, v_rel) -> bool:
        """Replace a body's orbit by the Kepler orbit through (r_rel, v_rel).

        r_rel, v_rel are relative to the body's parent.  Retrograde orbits
        are handled by mirroring.  Returns False if the new orbit is
        unbound (or too eccentric to keep), i.e. the body is flung away.
        """
        k = ORBIT_OF_BODY[body]
        parent = BODIES[body].parent
        mu = G * (self.mass[parent] + self.mass[body])
        x, y = float(r_rel[0]), float(r_rel[1])
        vx, vy = float(v_rel[0]), float(v_rel[1])
        d = 1.0 if x * vy - y * vx >= 0 else -1.0
        y, vy = d * y, d * vy
        r = math.hypot(x, y)
        v2 = vx * vx + vy * vy
        eps = 0.5 * v2 - mu / r
        if eps >= 0:
            return False
        a = -mu / (2.0 * eps)
        rv = x * vx + y * vy
        ex = ((v2 - mu / r) * x - rv * vx) / mu
        ey = ((v2 - mu / r) * y - rv * vy) / mu
        e = math.hypot(ex, ey)
        if e >= 0.97:
            return False
        w = math.atan2(ey, ex) if e > 1e-10 else 0.0
        cw, sw = math.cos(w), math.sin(w)
        f = math.atan2(-sw * x + cw * y, cw * x + sw * y)
        E = 2.0 * math.atan2(math.sqrt(1.0 - e) * math.sin(f / 2), math.sqrt(1.0 + e) * math.cos(f / 2))
        Mean = E - e * math.sin(E)
        self.a0[k], self.adot[k] = a, 0.0
        self.e0[k], self.edot[k] = e, 0.0
        self.w0[k], self.wdot[k] = w, 0.0
        self.L0[k], self.Ldot[k] = w + Mean, math.sqrt(mu / a ** 3)
        self.t0[k], self.dir[k] = t, d
        self.version += 1
        return True

    def orbit_change(self, body: int, t: float, r_rel, v_rel) -> Tuple[str, float, float, float]:
        """How much a new state (relative to the parent) changes a body's orbit.

        Returns (status, a_old, a_new, e_new); status is "unbound" (escapes its
        parent), "knocked" (orbit size changed by more than KNOCKOUT_DA, or
        eccentricity above KNOCKOUT_E) or "kept".
        """
        k = ORBIT_OF_BODY[body]
        parent = BODIES[body].parent
        mu = G * (self.mass[parent] + self.mass[body])
        a_old = float(self._elements(t)[0][k])
        r = np.asarray(r_rel, dtype=float)
        v = np.asarray(v_rel, dtype=float)
        rm = float(np.hypot(*r))
        v2 = float(v @ v)
        eps = 0.5 * v2 - mu / rm
        if eps >= 0:
            return "unbound", a_old, math.inf, math.inf
        a_new = -mu / (2.0 * eps)
        e_vec = ((v2 - mu / rm) * r - float(r @ v) * v) / mu
        e_new = float(np.hypot(*e_vec))
        if e_new >= 0.97:
            return "unbound", a_old, a_new, e_new
        if abs(a_new / a_old - 1.0) > KNOCKOUT_DA or e_new > KNOCKOUT_E:
            return "knocked", a_old, a_new, e_new
        return "kept", a_old, a_new, e_new

    def table(self) -> "EphemerisTable":
        """Fast interpolating view of this ephemeris (rebuilt after any change)."""
        tab = self.__dict__.get("_table")
        if tab is None or tab.version != self.version:
            tab = EphemerisTable(self)
            self._table = tab
        return tab

    def destroy(self, body: int) -> None:
        self.alive[body] = False
        self.version += 1

    def add_mass(self, body: int, m: float, extra_radius: float) -> None:
        """Absorb a shot: masses add, volumes add."""
        self.mass[body] += m
        self.radius[body] = (self.radius[body] ** 3 + extra_radius ** 3) ** (1.0 / 3.0)
        self.version += 1


class EphemerisTable:
    """Positions and velocities sampled every STEP and Hermite-interpolated.

    The integrator asks for body positions ~7 times per step; evaluating
    Kepler's equation for ten orbits each time is the main cost.  A cubic
    Hermite fit through exact positions AND velocities on a 6-hour grid is
    accurate to ~10 m (the Moon) and several times faster.  Chunks of the
    grid are built on demand and kept (LRU), so long flights cost nothing
    up front.
    """

    STEP = 0.25 * DAY
    CHUNK = 2048
    MAX_CHUNKS = 48

    def __init__(self, eph: Ephemeris):
        self.eph = eph
        self.version = eph.version
        self.chunks: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def _chunk(self, c: int):
        ch = self.chunks.get(c)
        if ch is None:
            if len(self.chunks) >= self.MAX_CHUNKS:
                self.chunks.pop(next(iter(self.chunks)))
            ts = (c * self.CHUNK + np.arange(self.CHUNK + 1)) * self.STEP
            ch = self.eph.state(ts)
            self.chunks[c] = ch
        return ch

    def _locate(self, t: float):
        x = t / self.STEP
        i = math.floor(x)
        s = x - i
        c = i // self.CHUNK
        P, V = self._chunk(c)
        j = i - c * self.CHUNK
        return P, V, j, s

    def positions(self, t: float) -> np.ndarray:
        P, V, j, s = self._locate(t)
        s2, s3 = s * s, s * s * s
        h = self.STEP
        return ((2 * s3 - 3 * s2 + 1) * P[j] + (s3 - 2 * s2 + s) * h * V[j]
                + (3 * s2 - 2 * s3) * P[j + 1] + (s3 - s2) * h * V[j + 1])

    def state(self, t: float):
        P, V, j, s = self._locate(t)
        s2, s3 = s * s, s * s * s
        h = self.STEP
        pos = ((2 * s3 - 3 * s2 + 1) * P[j] + (s3 - 2 * s2 + s) * h * V[j]
               + (3 * s2 - 2 * s3) * P[j + 1] + (s3 - s2) * h * V[j + 1])
        vel = ((6 * s2 - 6 * s) / h * P[j] + (3 * s2 - 4 * s + 1) * V[j]
               + (6 * s - 6 * s2) / h * P[j + 1] + (3 * s2 - 2 * s) * V[j + 1])
        return pos, vel


# =============================================================================
# The shot: adaptive Dormand-Prince integration through the solar system
# =============================================================================

# Dormand-Prince 5(4) tableau.
_C2, _C3, _C4, _C5 = 1 / 5, 3 / 10, 4 / 5, 8 / 9
_A21 = 1 / 5
_A31, _A32 = 3 / 40, 9 / 40
_A41, _A42, _A43 = 44 / 45, -56 / 15, 32 / 9
_A51, _A52, _A53, _A54 = 19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729
_A61, _A62, _A63, _A64, _A65 = 9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656
_B1, _B3, _B4, _B5, _B6 = 35 / 384, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84
_E1, _E3, _E4, _E5, _E6, _E7 = (71 / 57600, -71 / 16695, 71 / 1920,
                                -17253 / 339200, 22 / 525, -1 / 40)

PREDICT_RTOL = 1e-10        # the trajectory you fly
SCAN_RTOL = 1e-7            # the targeting computer's coarse scan
REFINE_RTOL = 1e-8
PREVIEW_RTOL = 1e-8
STEP_ETA = 0.25             # a step may close at most this fraction of a gap
ESCAPE_DISTANCE = 150 * AU


def station_velocity(pos) -> np.ndarray:
    """A launch station sits on a circular, prograde orbit around the Sun."""
    x, y = float(pos[0]), float(pos[1])
    r = math.hypot(x, y)
    v = math.sqrt(G * BODIES[SUN].mass / r)
    return np.array([-y / r * v, x / r * v])


def launch_states(eph: Ephemeris, t0: float, angles_rel, speed: float, mass: float = 0.0,
                  site=None):
    """Start states for shots.

    site None: fired straight up from Earth's mass driver; the speed is
    relative to Earth, and the shot starts clear of Earth by its own radius
    (a big slug is big).  A radial launch keeps the departure straight, so
    the shot leaves along its aim direction.
    site (x, y): fired from a launch station at that point, which orbits the
    Sun on a circular prograde orbit; the speed is relative to the station.

    angles_rel are measured counter-clockwise from the launch site's
    direction of motion (0 = prograde, 180 = retrograde).
    """
    angles = np.atleast_1d(np.asarray(angles_rel, dtype=float))
    if site is None:
        P, V = eph.state(t0)
        ve = V[EARTH]
        u = _unit(math.atan2(ve[1], ve[0]) + angles)
        r0 = P[EARTH] + (eph.radius[EARTH] + LAUNCH_ALTITUDE + (slug_radius(mass) if mass else 0.0)) * u
        return r0, V[EARTH] + speed * u
    pos = np.asarray(site, dtype=float)
    vs = station_velocity(pos)
    u = _unit(math.atan2(vs[1], vs[0]) + angles)
    return np.repeat(pos[None, :], len(angles), axis=0), vs + speed * u


def _unit(ang) -> np.ndarray:
    return np.stack([np.cos(ang), np.sin(ang)], axis=1)


def prograde_angle(eph: Ephemeris, t: float, site=None) -> float:
    """World angle of the launch site's velocity at time t (the aim reference)."""
    if site is not None:
        vs = station_velocity(site)
        return math.atan2(vs[1], vs[0])
    _, V = eph.state(t)
    return math.atan2(V[EARTH, 1], V[EARTH, 0])


class Flight:
    """K shots (same start time and mass) integrated together, time-sliced.

    All shots share a step size (the smallest any of them needs); shots that
    hit something or leave the solar system drop out.  For every shot the
    closest approach to `target` is tracked with its SIGNED miss distance
    (the sign tells which side the shot passes on) - the targeting
    computer's root-finding works on that sign.

    call advance(seconds) until it returns True.
    """

    def __init__(self, eph: Ephemeris, t0: float, r0, v0, mass: float, t_end: float,
                 target: int, rtol: float = PREDICT_RTOL, store: bool = False,
                 stop_dist: float = 0.0):
        """stop_dist > 0: stop once the (single) shot is that far from its start."""
        self.eph = eph
        self.stop_dist = stop_dist
        # Shots heading out well beyond the target's orbit are done.
        pT = eph.positions(t0)[target]
        self.escape_r = max(2.5 * float(np.hypot(*pT)), 3.0 * AU) if target > 0 else ESCAPE_DISTANCE
        self.t0 = self.t = float(t0)
        self.t_end = float(t_end)
        self.r = np.array(r0, dtype=float).reshape(-1, 2)
        self.v = np.array(v0, dtype=float).reshape(-1, 2)
        K = len(self.r)
        self.K = K
        self.mass = float(mass)
        self.target = target
        self.rtol = rtol
        alive = eph.alive.copy()
        self.alive = alive
        self.mu = np.where(alive, G * (eph.mass + self.mass), 0.0)
        rs = slug_radius(self.mass)
        capture = np.array([hitbox_radius(R, b, b == target) for b, R in enumerate(eph.radius)])
        self.rsum2 = np.where(alive, (capture + rs) ** 2, -1.0)
        # The shot's own pull on every body, summed over the flight (only for
        # the single stored trajectory): the velocity it gives each body
        # (kick) and how far that has moved the body from its orbit (dr).
        self.kick = np.zeros((N_BODIES, 2))
        self.dr = np.zeros((N_BODIES, 2))
        self.active = np.ones(K, dtype=bool)
        self.tab = eph.table()
        self.P, self.V = self.tab.state(self.t)
        self.acc = self._accel(self.P, self.r)
        self.h = 20.0
        self.hit_body = np.full(K, -1)
        self.hit_t = np.full(K, np.nan)
        self.hit_pos = np.full((K, 2), np.nan)
        self.hit_vrel = np.full((K, 2), np.nan)       # shot velocity relative to the body
        self.end_reason = np.zeros(K, dtype=int)      # 0 flying, 1 hit, 2 time up, 3 escaped
        self.c_d = np.full(K, np.inf)                 # closest approach to target [m]
        self.c_t = np.full(K, np.nan)
        self.c_b = np.full(K, np.nan)                 # signed miss distance [m]
        self.c_v = np.full(K, np.nan)                 # relative speed there
        self.c_pos = np.full((K, 2), np.nan)
        self.store = store and K == 1
        self.r_start = self.r[0].copy()
        self.path_t = [self.t]
        self.path_r = [self.r[0].copy()]
        self.path_v = [self.v[0].copy()]
        self.path_dr = [np.zeros((N_BODIES, 2))]
        self.path_kick = [np.zeros((N_BODIES, 2))]
        self.steps = 0
        self.done = False
        if not alive[target]:
            self.target = -1

    @property
    def progress(self) -> float:
        span = self.t_end - self.t0
        return 1.0 if self.done or span <= 0 else min(1.0, (self.t - self.t0) / span)

    def _accel(self, P, r):
        d = P[None, :, :] - r[:, None, :]
        r2 = np.einsum("knj,knj->kn", d, d)
        w = self.mu / (r2 * np.sqrt(r2))
        return np.einsum("kn,knj->kj", w, d)

    def advance(self, budget: float) -> bool:
        deadline = time.perf_counter() + budget
        while not self.done:
            self._step()
            if time.perf_counter() > deadline:
                break
        return self.done

    def _finish(self):
        still = self.active & (self.end_reason == 0)
        self.end_reason[still] = 2
        self.active[:] = False
        self.done = True

    def _step(self):
        idx = np.flatnonzero(self.active)
        if idx.size == 0 or self.t >= self.t_end:
            self._finish()
            return
        eph = self.tab
        t = self.t
        r, v, a1 = self.r[idx], self.v[idx], self.acc[idx]
        P0, V0 = self.P, self.V
        alive = self.alive

        # ---- step-size limit from close approaches -------------------------
        d0 = P0[None] - r[:, None]
        vr0 = V0[None] - v[:, None]                       # body velocity relative to shot
        dist = np.sqrt(np.einsum("knj,knj->kn", d0, d0))
        closing = np.einsum("knj,knj->kn", d0, vr0) < 0
        vrel = np.sqrt(np.einsum("knj,knj->kn", vr0, vr0))
        lim = np.where(closing & alive[None], STEP_ETA * dist / np.maximum(vrel, 1e-9), np.inf)
        h = min(self.h, self.t_end - t, float(lim.min()))
        h = max(h, 1e-3)

        # ---- Dormand-Prince stages (second-order system r' = v, v' = a) ----
        for _attempt in range(16):
            kr1, kv1 = v, a1
            r2 = r + h * _A21 * kr1
            v2 = v + h * _A21 * kv1
            kv2 = self._accel(eph.positions(t + _C2 * h), r2)
            r3 = r + h * (_A31 * kr1 + _A32 * v2)
            v3 = v + h * (_A31 * kv1 + _A32 * kv2)
            kv3 = self._accel(eph.positions(t + _C3 * h), r3)
            r4 = r + h * (_A41 * kr1 + _A42 * v2 + _A43 * v3)
            v4 = v + h * (_A41 * kv1 + _A42 * kv2 + _A43 * kv3)
            kv4 = self._accel(eph.positions(t + _C4 * h), r4)
            r5 = r + h * (_A51 * kr1 + _A52 * v2 + _A53 * v3 + _A54 * v4)
            v5 = v + h * (_A51 * kv1 + _A52 * kv2 + _A53 * kv3 + _A54 * kv4)
            kv5 = self._accel(eph.positions(t + _C5 * h), r5)
            P1, V1 = eph.state(t + h)
            r6 = r + h * (_A61 * kr1 + _A62 * v2 + _A63 * v3 + _A64 * v4 + _A65 * v5)
            v6 = v + h * (_A61 * kv1 + _A62 * kv2 + _A63 * kv3 + _A64 * kv4 + _A65 * kv5)
            kv6 = self._accel(P1, r6)
            rn = r + h * (_B1 * kr1 + _B3 * v3 + _B4 * v4 + _B5 * v5 + _B6 * v6)
            vn = v + h * (_B1 * kv1 + _B3 * kv3 + _B4 * kv4 + _B5 * kv5 + _B6 * kv6)
            kv7 = self._accel(P1, rn)
            er = h * (_E1 * kr1 + _E3 * v3 + _E4 * v4 + _E5 * v5 + _E6 * v6 + _E7 * vn)
            ev = h * (_E1 * kv1 + _E3 * kv3 + _E4 * kv4 + _E5 * kv5 + _E6 * kv6 + _E7 * kv7)
            sr = 1.0 + self.rtol * np.maximum(np.hypot(*r.T), np.hypot(*rn.T))
            sv = 1e-6 + self.rtol * np.maximum(np.hypot(*v.T), np.hypot(*vn.T))
            err = float(np.max(np.maximum(np.hypot(*er.T) / sr, np.hypot(*ev.T) / sv)))
            if err <= 1.0 or h <= 1e-3:
                break
            h = max(1e-3, h * max(0.2, 0.9 * err ** -0.2))
        grow = 5.0 if err == 0 else min(5.0, max(0.2, 0.9 * err ** -0.2))
        self.h = h * grow

        # ---- swept collision test against every body -----------------------
        d1 = P1[None] - rn[:, None]
        seg = d1 - d0
        A = np.einsum("knj,knj->kn", seg, seg)
        B = 2.0 * np.einsum("knj,knj->kn", d0, seg)
        C = dist * dist - self.rsum2[None]
        disc = B * B - 4.0 * A * C
        with np.errstate(invalid="ignore", divide="ignore"):
            s_in = (-B - np.sqrt(np.maximum(disc, 0.0))) / (2.0 * A)
        hit = (alive[None] & (((disc >= 0) & (s_in >= 0) & (s_in <= 1) & (A > 0)) | (C <= 0)))
        s_hit = np.where(hit, np.where(C <= 0, 0.0, s_in), np.inf)
        first = np.argmin(s_hit, axis=1)
        s_first = s_hit[np.arange(len(idx)), first]
        did_hit = np.isfinite(s_first)

        # ---- closest approach to the target ---------------------------------
        T = self.target
        if T >= 0:
            dT, sT = d0[:, T], seg[:, T]
            aa = np.einsum("kj,kj->k", sT, sT)
            with np.errstate(invalid="ignore", divide="ignore"):
                s_c = np.where(aa > 0, -np.einsum("kj,kj->k", dT, sT) / aa, 0.0)
            s_c = np.clip(s_c, 0.0, 1.0)
            s_c = np.where(did_hit, np.minimum(s_c, s_first), s_c)
            p = -(dT + s_c[:, None] * sT)                        # shot relative to target
            q = (1 - s_c)[:, None] * (v - V0[T]) + s_c[:, None] * (vn - V1[T])
            dist_c = np.hypot(*p.T)
            better = dist_c < self.c_d[idx]
            if better.any():
                j = idx[better]
                qn = np.maximum(np.hypot(*q[better].T), 1e-9)
                self.c_d[j] = dist_c[better]
                self.c_t[j] = t + s_c[better] * h
                self.c_b[j] = (p[better, 0] * q[better, 1] - p[better, 1] * q[better, 0]) / qn
                self.c_v[j] = qn
                self.c_pos[j] = r[better] + s_c[better][:, None] * (rn[better] - r[better])

        # ---- the shot's pull on each body (trapezoid rule) --------------------
        if self.store and self.mass > 0:
            gm = G * self.mass
            a0 = -gm * d0[0] / (np.hypot(*d0[0].T) ** 3)[:, None]
            a1 = -gm * d1[0] / (np.hypot(*d1[0].T) ** 3)[:, None]
            frac = float(s_first[0]) if did_hit[0] else 1.0
            dv = np.where(alive[:, None], 0.5 * h * frac * (a0 + a1), 0.0)
            self.dr += h * frac * (self.kick + 0.5 * dv)
            self.kick += dv

        # ---- commit ----------------------------------------------------------
        self.r[idx] = rn
        self.v[idx] = vn
        self.acc[idx] = kv7
        if did_hit.any():
            k = np.flatnonzero(did_hit)
            j = idx[k]
            b = first[k]
            s = s_first[k][:, None]
            self.hit_body[j] = b
            self.hit_t[j] = t + s[:, 0] * h
            self.hit_pos[j] = r[k] + s * (rn[k] - r[k])
            self.hit_vrel[j] = (1 - s) * (v[k] - V0[b]) + s * (vn[k] - V1[b])
            self.end_reason[j] = 1
            self.active[j] = False
            # A shot entering the target's hitbox: its true closest approach
            # is the periapsis of the two-body flyby from here, signed by the
            # side it passes on (so aiming can home in on dead centre).
            on_t = b == T
            if T >= 0 and on_t.any():
                jj, kk = j[on_t], k[on_t]
                ss = s[on_t]
                pT = (1 - ss) * P0[T] + ss * P1[T]
                rr = self.hit_pos[jj] - pT
                vv = self.hit_vrel[jj]
                mu = self.mu[T]
                hh = rr[:, 0] * vv[:, 1] - rr[:, 1] * vv[:, 0]
                v2 = np.einsum("kj,kj->k", vv, vv)
                rm = np.hypot(*rr.T)
                ev = ((v2 - mu / rm)[:, None] * rr - np.einsum("kj,kj->k", rr, vv)[:, None] * vv) / mu
                ee = np.hypot(*ev.T)
                q = hh * hh / (mu * (1.0 + ee))
                self.c_d[jj] = q
                self.c_b[jj] = np.where(hh >= 0, q, -q)
                self.c_t[jj] = self.hit_t[jj]
                self.c_pos[jj] = pT
        gone = (np.hypot(*rn.T) > self.escape_r) & (np.einsum("kj,kj->k", rn, vn) > 0) & ~did_hit
        if gone.any():
            self.end_reason[idx[gone]] = 3
            self.active[idx[gone]] = False
        self.t = t + h
        self.P, self.V = P1, V1
        self.steps += 1
        if self.store:
            self.path_dr.append(self.dr.copy())
            self.path_kick.append(self.kick.copy())
            if did_hit[0]:
                s = float(s_first[0])
                self.path_t.append(t + s * h)
                self.path_r.append(r[0] + s * (rn[0] - r[0]))
                self.path_v.append((1 - s) * v[0] + s * vn[0])
            else:
                self.path_t.append(self.t)
                self.path_r.append(rn[0].copy())
                self.path_v.append(vn[0].copy())
        if self.stop_dist and float(np.hypot(*(self.r[0] - self.r_start))) > self.stop_dist:
            self._finish()
        elif not self.active.any() or self.t >= self.t_end:
            self._finish()


def hermite(ts: np.ndarray, rs: np.ndarray, vs: np.ndarray, t: float) -> np.ndarray:
    """Cubic Hermite interpolation of a stored trajectory at time t."""
    if t <= ts[0]:
        return rs[0].copy()
    if t >= ts[-1]:
        return rs[-1].copy()
    i = int(np.searchsorted(ts, t)) - 1
    i = max(0, min(i, len(ts) - 2))
    h = ts[i + 1] - ts[i]
    if h <= 0:
        return rs[i + 1].copy()
    s = (t - ts[i]) / h
    h00 = 2 * s ** 3 - 3 * s ** 2 + 1
    h10 = s ** 3 - 2 * s ** 2 + s
    h01 = -2 * s ** 3 + 3 * s ** 2
    h11 = s ** 3 - s ** 2
    return h00 * rs[i] + h10 * h * vs[i] + h01 * rs[i + 1] + h11 * h * vs[i + 1]


@dataclass
class ShotParams:
    t0: float            # launch time [s since J2000]
    angle: float         # aim, radians from the launch site's prograde (counter-clockwise)
    speed: float         # launch speed relative to the launch site [m/s]
    mass: float          # kg
    site: Optional[Tuple[float, float]] = None   # None = Earth, else a station position

    def copy(self) -> "ShotParams":
        return ShotParams(self.t0, self.angle, self.speed, self.mass, self.site)


class Prediction:
    """The full trajectory of one shot, computed a slice at a time.

    When done, `kind` is "hit" (the target), "other" (another body),
    "escaped" or "miss", with impact data where relevant.  The stored path
    is what the flight replays.
    """

    def __init__(self, eph: Ephemeris, target: int, params: ShotParams, horizon: float,
                 rtol: float = PREDICT_RTOL):
        self.eph = eph
        self.target = target
        self.params = params.copy()
        r0, v0 = launch_states(eph, params.t0, [params.angle], params.speed, params.mass, params.site)
        self.flight = Flight(eph, params.t0, r0, v0, params.mass, params.t0 + horizon,
                             target, rtol, store=True)
        self.done = False
        self.kind = ""
        self.hit_body = -1
        self.t_hit = math.nan
        self.v_imp = 0.0
        self.v_imp_vec = np.zeros(2)
        self.energy = 0.0
        self.U = 0.0
        self.v_entry = 0.0
        self.direct = False
        self.zone = ""
        self.q = math.inf
        self.graze_factor = 0.0
        self.flyby_kick = np.zeros(2)
        self.closest = math.inf
        self.t_closest = math.nan
        self.closest_pos = np.full(2, np.nan)
        self.t_play_end = params.t0
        self.kick = np.zeros((N_BODIES, 2))
        self.dr = np.zeros((N_BODIES, 2))
        self._arrays = None

    @property
    def progress(self) -> float:
        return self.flight.progress

    def advance(self, budget: float) -> bool:
        if not self.done and self.flight.advance(budget):
            self._finalize()
        return self.done

    def path(self):
        """(ts, rs, vs) arrays of the computed part of the trajectory."""
        f = self.flight
        n = len(f.path_t)
        if self._arrays is None or len(self._arrays[0]) != n:
            self._arrays = (np.array(f.path_t), np.array(f.path_r), np.array(f.path_v))
        return self._arrays

    def position(self, t: float) -> np.ndarray:
        ts, rs, vs = self.path()
        return hermite(ts, rs, vs, t)

    def _history(self, hist, t: float) -> np.ndarray:
        ts = self.path()[0]
        if len(hist) != len(ts):
            return np.zeros((N_BODIES, 2))
        if t <= ts[0]:
            return hist[0]
        if t >= ts[-1]:
            return hist[-1]
        i = int(np.searchsorted(ts, t)) - 1
        u = (t - ts[i]) / max(ts[i + 1] - ts[i], 1e-9)
        return (1 - u) * hist[i] + u * hist[i + 1]

    def displacement(self, t: float) -> np.ndarray:
        """How far the shot's gravity has pulled every body off its orbit by
        time t (N_BODIES x 2), interpolated between integration steps."""
        return self._history(self.flight.path_dr, t)

    def kick_at(self, t: float) -> np.ndarray:
        """The velocity the shot's gravity has given every body by time t."""
        return self._history(self.flight.path_kick, t)

    @property
    def t_out(self) -> float:
        """When the shot's story ends: impact, or the end of the replay."""
        return self.t_hit if self.kind in ("hit", "other") else self.t_play_end

    def _finalize(self):
        f, eph, T = self.flight, self.eph, self.target
        self.done = True
        self.hit_body = int(f.hit_body[0])
        self.closest = float(f.c_d[0])
        self.t_closest = float(f.c_t[0])
        self.closest_pos = f.c_pos[0].copy()
        self.kick = f.kick.copy()
        self.dr = f.dr.copy()
        if self.hit_body >= 0:
            self.t_hit = float(f.hit_t[0])
            self.v_imp_vec = f.hit_vrel[0].copy()
            self.v_entry = float(np.hypot(*self.v_imp_vec))
            b = self.hit_body
            self._classify_hit(b, f.hit_pos[0] - eph.positions(self.t_hit)[b], self.v_imp_vec.copy())
            self.U = binding_energy(eph.mass[b], eph.radius[b])
            self.kind = "hit" if b == T else "other"
            self.t_play_end = self.t_hit
            return
        self.kind = "miss"
        if f.end_reason[0] == 3:              # left the region: is it unbound from the Sun?
            r, v = f.r[0], f.v[0]
            if 0.5 * float(v @ v) - G * (eph.mass[SUN] + self.params.mass) / float(np.hypot(*r)) > 0:
                self.kind = "escaped"
        # End the replay once the shot is clearly past the target.
        ts, rs, _ = self.path()
        self.t_play_end = float(ts[-1])
        if T >= 0 and math.isfinite(self.t_closest) and len(ts) > 1:
            dist = np.hypot(*(rs - eph.positions(ts)[:, T]).T)
            far = max(4.0 * self.closest, 80.0 * eph.radius[T])
            after = np.flatnonzero((ts > self.t_closest) & (dist > far))
            if after.size:
                self.t_play_end = float(ts[after[0]])

    def _classify_hit(self, b: int, r, v) -> None:
        """Work out what a shot that entered body b's hitbox really does.

        From the entry state (r, v relative to the body) the rest of the
        encounter is a two-body orbit with mu = G (M + m).  Its closest
        approach q decides:
          * q <= R + r_slug: a DEAD-ON hit.  Impact speed at the surface from
            energy conservation,  v^2 = v_entry^2 + 2 mu (1/R_surf - 1/r_entry).
          * otherwise a GRAZE: the shot swings past at distance q.  Its energy
            at closest approach sets the damage, and the flyby's exact
            momentum exchange - the relative velocity turns by the hyperbola's
            deflection, so the body gets  dv = -m/(M+m) * v_inf (u_out - u_in)
            - is the gravitational kick it receives.
        A shot captured into orbit (bound encounter) counts as dead-on.
        """
        eph, m = self.eph, self.params.mass
        M, R = eph.mass[b], eph.radius[b]
        r_surf = R + slug_radius(m)
        mu = G * (M + m)
        rm = float(np.hypot(*r))
        v2 = float(v @ v)
        h = float(r[0] * v[1] - r[1] * v[0])
        eps = 0.5 * v2 - mu / rm
        e_vec = ((v2 - mu / rm) * r - float(r @ v) * v) / mu
        e = float(np.hypot(*e_vec))
        q = h * h / (mu * (1.0 + e)) if e > 0 else rm
        self.flyby_kick = np.zeros(2)
        self.q = q
        if b in (SUN, EARTH) or q <= r_surf:
            self.direct = True
            self.zone = "direct"
            v_s = math.sqrt(v2 + 2 * mu * max(0.0, 1 / r_surf - 1 / max(rm, r_surf)))
            self.v_imp = v_s
            self.v_imp_vec = v * (v_s / math.sqrt(v2)) if v2 > 0 else v
            self.energy = collision_energy(m, M, v_s)
            self.graze_factor = 1.0
            return
        self.direct = False
        H = hitbox_radius(R, b, b == self.target)
        bH = BULLSEYE * H
        v_q = math.sqrt(v2 + 2 * mu * (1 / q - 1 / rm))
        self.v_imp = v_q
        self.energy = collision_energy(m, M, v_q)
        if q <= bH:
            self.zone = "bullseye"
            self.graze_factor = 1.0
        else:
            self.zone = "outer"
            f = min(1.0, max(0.0, (H - q) / max(H - bH, 1.0)))
            self.graze_factor = GRAZE_MIN + (GRAZE_MAX - GRAZE_MIN) * f ** 1.5
        if eps <= 0 or e <= 1.0:          # captured into orbit: no clean flyby kick
            return
        v_inf = math.sqrt(2 * eps)
        w = math.atan2(e_vec[1], e_vec[0])
        nu = math.acos(-1.0 / e)
        sgn = 1.0 if h >= 0 else -1.0
        u_out = np.array([math.cos(w + sgn * nu), math.sin(w + sgn * nu)])
        u_in = -np.array([math.cos(w - sgn * nu), math.sin(w - sgn * nu)])
        self.flyby_kick = -(m / (M + m)) * v_inf * (u_out - u_in)

    def score_if_destroyed(self) -> int:
        if self.kind != "hit":
            return 0
        return shot_score(self.U, self.params.mass, self.params.speed)


class PreviewTrack:
    """The tracking line: the first part of a shot's path only.

    Integrated with a looser tolerance than the real flight (the difference
    is far below a pixel) and stopped once the shot has covered
    PREVIEW_FRACTION of the distance to the target, so it is cheap enough
    to recompute continuously while the player adjusts the aim.
    """

    def __init__(self, eph: Ephemeris, target: int, params: ShotParams, horizon: float,
                 fraction: float):
        self.params = params.copy()
        r0, v0 = launch_states(eph, params.t0, [params.angle], params.speed, params.mass, params.site)
        P = eph.positions(params.t0)
        D = float(np.hypot(*(P[target] - r0[0]))) if eph.alive[target] else AU
        self.flight = Flight(eph, params.t0, r0, v0, params.mass, params.t0 + fraction * horizon,
                             target, PREVIEW_RTOL, store=True, stop_dist=fraction * D)
        self.done = False
        self.eph_version = eph.version
        self.world_angle = prograde_angle(eph, params.t0, params.site) + params.angle
        self.origin = r0[0].copy()
        self._arrays = None

    def advance(self, budget: float) -> bool:
        if not self.done:
            self.done = self.flight.advance(budget)
        return self.done

    def path(self):
        f = self.flight
        n = len(f.path_t)
        if self._arrays is None or len(self._arrays[0]) != n:
            self._arrays = (np.array(f.path_t), np.array(f.path_r), np.array(f.path_v))
        return self._arrays


@dataclass
class Solution:
    angle: float
    t_arrival: float
    v_rel: float


class AimSolver:
    """Targeting computer: every launch direction that hits the target.

    Not offered to players (aiming is your job); the self-test and the
    level design use it to prove every target can be hit and broken.

    1. Scan: integrate SCAN_K shots fanned out over 360 degrees at once.
    2. Bracket: between neighbouring directions whose signed miss distance
       changes sign, a hit must exist (the miss distance is continuous).
    3. Refine: subdivide each bracket, REFINE_K shots at a time, until the
       middle of the hit is found to a fraction of the target's radius.
    Everything is time-sliced: call advance(seconds) until it returns True.
    """

    SCAN_K = 144
    REFINE_K = 24
    MAX_BRACKETS = 3
    MAX_PASSES = 7

    def __init__(self, eph: Ephemeris, target: int, t0: float, speed: float, mass: float,
                 horizon: float, center: Optional[float] = None, half_width: float = 0.0,
                 enough: int = 3, site=None):
        """center/half_width: search only a small fan of directions around
        `center` (re-aiming after a small change) instead of all 360 deg."""
        self.eph, self.target, self.t0 = eph, target, t0
        self.speed, self.mass, self.horizon = speed, mass, horizon
        self.enough = enough
        self.site = site
        P = eph.positions(t0)
        self.earth0 = P[EARTH].copy() if site is None else np.asarray(site, dtype=float)
        self.threshold = max(0.3 * float(np.hypot(*(P[target] - self.earth0))),
                             200.0 * eph.radius[target])
        self.local = center is not None
        if self.local:
            self.angles = center + np.linspace(-half_width, half_width, 25)
            self.cur = self._flight(self.angles, t0 + horizon, REFINE_RTOL)
        else:
            self.angles = np.linspace(-math.pi, math.pi, self.SCAN_K, endpoint=False)
            self.cur = self._flight(self.angles, t0 + horizon, SCAN_RTOL)
        self.phase = "scan"
        self.queue: List[dict] = []
        self.bracket: Optional[dict] = None
        self.solutions: List[Solution] = []
        self.done = False
        self.n_brackets = 0

    @property
    def progress(self) -> float:
        if self.done:
            return 1.0
        if self.phase == "scan":
            return 0.6 * self.cur.progress
        total = max(1, self.n_brackets)
        finished = total - len(self.queue) - (1 if self.bracket else 0)
        step = self.bracket["passes"] / self.MAX_PASSES if self.bracket else 0.0
        return 0.6 + 0.4 * min(1.0, (finished + step) / total)

    def _flight(self, angles, t_end, rtol) -> Flight:
        r0, v0 = launch_states(self.eph, self.t0, angles, self.speed, self.mass, self.site)
        return Flight(self.eph, self.t0, r0, v0, self.mass, t_end, self.target, rtol)

    def _metrics(self, f: Flight):
        T = self.target
        other = (f.hit_body >= 0) & (f.hit_body != T)
        valid = np.isfinite(f.c_b) & ~other & (f.c_d < self.threshold)
        return f.c_b, valid, f.hit_body == T, f.c_t, f.c_v

    def advance(self, budget: float) -> bool:
        deadline = time.perf_counter() + budget
        while not self.done:
            left = deadline - time.perf_counter()
            if left <= 0:
                break
            if not self.cur.done:
                self.cur.advance(left)
                continue
            self._process()
        return self.done

    def _start_bracket(self):
        if not self.queue or len(self.solutions) >= self.enough:
            self.bracket = None
            self.solutions.sort(key=lambda s: s.t_arrival)
            self.done = True
            return
        br = self.queue.pop(0)
        br["passes"] = br.get("passes", 0)
        self.bracket = br
        self._launch_refine()

    def _launch_refine(self):
        br = self.bracket
        a, b = br["a"], br["b"]
        # Near a root the miss distance is almost linear in the angle, so a
        # secant estimate lets the next fan concentrate around it (the
        # bracket ends stay in, so a bad guess costs nothing but one pass).
        ba, bb = br["ba"], br["bb"]
        if br["passes"] >= 1 and np.isfinite(ba) and np.isfinite(bb) and ba != bb and np.sign(ba) != np.sign(bb):
            guess = a + (b - a) * ba / (ba - bb)
            w = (b - a) / 6.0
            inner = np.clip(np.linspace(guess - w, guess + w, self.REFINE_K), min(a, b), max(a, b))
            inner = np.unique(inner)
            inner = inner[(inner != a) & (inner != b)]
        else:
            inner = np.linspace(a, b, self.REFINE_K + 2)[1:-1]
        t_enc = br["t_enc"] - self.t0
        t_end = self.t0 + min(self.horizon, 1.3 * t_enc + 3 * DAY)
        br["inner"] = inner
        self.cur = self._flight(inner, t_end, REFINE_RTOL)

    def _process(self):
        T = self.target
        if self.phase == "scan":
            b, valid, hit, ct, cv = self._metrics(self.cur)
            K = len(self.angles)
            step = self.angles[1] - self.angles[0]
            brackets = []
            for i in range(K - 1 if self.local else K):
                j = (i + 1) % K
                if not (valid[i] and valid[j]):
                    continue
                crosses = np.sign(b[i]) != np.sign(b[j])
                if crosses or hit[i] or hit[j]:
                    brackets.append({
                        "a": self.angles[i], "b": self.angles[i] + step,
                        "ba": b[i], "bb": b[j], "ha": bool(hit[i]), "hb": bool(hit[j]),
                        "t_enc": float(np.nanmax([ct[i], ct[j]])),
                        "crosses": bool(crosses),
                        "score": float(min(self.cur.c_d[i], self.cur.c_d[j]))})
            # Brackets that straddle the centre line (the signed miss changes
            # sign) contain a dead-on hit; prefer them.
            brackets.sort(key=lambda d: (not d["crosses"], d["score"]))
            self.queue = brackets[:self.MAX_BRACKETS]
            self.n_brackets = len(self.queue)
            self.phase = "refine"
            self._start_bracket()
            return

        # ---- a refine pass finished --------------------------------------------
        br, f = self.bracket, self.cur
        b, valid, hit, ct, cv = self._metrics(f)
        angles = np.concatenate([[br["a"]], br["inner"], [br["b"]]])
        bs = np.concatenate([[br["ba"]], b, [br["bb"]]])
        ok = np.concatenate([[True], valid, [True]])
        hits = np.concatenate([[br["ha"]], hit, [br["hb"]]])
        br["passes"] += 1
        # Lever arm: how far a small change of angle moves the shot at the target.
        finite = np.isfinite(f.c_pos[:, 0])
        lever = (float(np.max(np.hypot(*(f.c_pos[finite] - self.earth0).T)))
                 if finite.any() else AU)
        width = abs(br["b"] - br["a"])
        R = self.eph.radius[T]
        inner_hits = np.flatnonzero(hit)
        if inner_hits.size and (width * lever < 0.25 * R or br["passes"] >= self.MAX_PASSES):
            k = inner_hits[np.argmin(np.abs(b[inner_hits]))]
            self._add_solution(float(br["inner"][k]), float(ct[k]), float(cv[k]))
            self._start_bracket()
            return
        pair = None
        for i in range(len(angles) - 1):
            if ok[i] and ok[i + 1] and np.sign(bs[i]) != np.sign(bs[i + 1]):
                pair = i
                break
        if pair is None and inner_hits.size:        # hit but no sign change: centre on it
            k = int(inner_hits[np.argmin(np.abs(b[inner_hits]))]) + 1
            pair = max(0, min(k - 1, len(angles) - 2))
        # A "bracket" made by a jump between two different encounters never
        # closes in on zero: give up on it when the miss stops shrinking.
        cd = np.where(valid, f.c_d, np.inf)
        best_d = float(np.min(cd)) if cd.size else math.inf
        if best_d > 0.5 * br.get("best_d", math.inf) and best_d > 20 * R:
            br["stalls"] = br.get("stalls", 0) + 1
        br["best_d"] = min(best_d, br.get("best_d", math.inf))
        converged_miss = not inner_hits.size and width * lever < 0.25 * R
        if (pair is None or br["passes"] >= self.MAX_PASSES or br.get("stalls", 0) >= 2
                or converged_miss):
            if inner_hits.size:
                k = inner_hits[np.argmin(np.abs(b[inner_hits]))]
                self._add_solution(float(br["inner"][k]), float(ct[k]), float(cv[k]))
            self._start_bracket()
            return
        i = pair
        cts = np.concatenate([[br["t_enc"]], ct, [br["t_enc"]]])
        br.update(a=float(angles[i]), b=float(angles[i + 1]), ba=float(bs[i]), bb=float(bs[i + 1]),
                  ha=bool(hits[i]), hb=bool(hits[i + 1]),
                  t_enc=float(np.nanmax([cts[i], cts[i + 1], br["t_enc"]])))
        self._launch_refine()

    def _add_solution(self, angle: float, t_arr: float, v_rel: float):
        angle = (angle + math.pi) % (2 * math.pi) - math.pi
        for s in self.solutions:
            if abs((s.angle - angle + math.pi) % (2 * math.pi) - math.pi) < 2e-4:
                return
        self.solutions.append(Solution(angle, t_arr, v_rel))


class Planner:
    """Auto-aim pipeline: direction first, then the smallest mass that breaks
    the target, re-aiming locally whenever the new mass bends the path.

    A heavy shot really does fly differently (every body pulls it with
    G (M + m)), so aim and mass are iterated until both settle.  Produces
    `params` and a finished `prediction`; `message` explains a failure.
    Time-sliced like everything else.
    """

    MAX_ROUNDS = 16
    REAIM_WIDTHS = (math.radians(0.25), math.radians(4.0))
    MAX_WORK = 40.0              # seconds of computing before giving up

    def __init__(self, eph: Ephemeris, target: int, params: ShotParams, horizon: float,
                 mass_range: Tuple[float, float], solutions: Optional[List[Solution]] = None,
                 solution_index: int = 0, set_mass: bool = True, solve: bool = True,
                 alternatives: bool = False):
        """solve=False: start from solutions[solution_index] instead of searching.
        alternatives=True: search for several distinct trajectories (Tab)."""
        self.eph, self.target, self.horizon = eph, target, horizon
        self.alternatives = alternatives
        self.params = params.copy()
        self.mass_range = mass_range
        self.set_mass = set_mass
        self.solutions: List[Solution] = list(solutions or [])
        self.solution_index = solution_index
        self.prediction: Optional[Prediction] = None
        self.solver: Optional[AimSolver] = None
        self.done = False
        self.success = False
        self.message = ""
        self.rounds = 0
        self.full_solves = 0
        self.mass_changed = False
        self.work = 0.0
        if solve:
            self._full_solve()
        else:
            if self.solutions:
                self.params.angle = self.solutions[self.solution_index].angle
            self._predict()

    # ---------------------------------------------------------------- stages

    def _full_solve(self):
        self.full_solves += 1
        self.stage = "solve"
        self.solver = AimSolver(self.eph, self.target, self.params.t0, self.params.speed,
                                self.params.mass, self.horizon,
                                enough=4 if self.alternatives else 1, site=self.params.site)

    def _reaim(self, wide: bool = False):
        self.stage = "reaim"
        self.reaim_wide = wide
        self.solver = AimSolver(self.eph, self.target, self.params.t0, self.params.speed,
                                self.params.mass, self.horizon, center=self.params.angle,
                                half_width=self.REAIM_WIDTHS[1 if wide else 0], enough=1,
                                site=self.params.site)

    def _predict(self):
        self.stage = "predict"
        self.prediction = Prediction(self.eph, self.target, self.params, self.horizon)

    @property
    def progress(self) -> float:
        if self.done:
            return 1.0
        base = min(0.9, 0.12 * self.rounds)
        if self.stage == "solve":
            return base + (1 - base) * 0.7 * self.solver.progress
        part = self.solver.progress if self.stage == "reaim" else self.prediction.progress
        return base + (1 - base) * (0.7 + 0.3 * part) * 0.5

    @property
    def status(self) -> str:
        if self.stage == "solve":
            return "Scanning every direction..." if self.solver.phase == "scan" else "Refining the aim..."
        if self.stage == "reaim":
            return "Re-aiming for the heavier shot..."
        return "Sizing the shot..." if self.mass_changed else "Checking the trajectory..."

    def _finish(self, success: bool, message: str = ""):
        self.done, self.success, self.message = True, success, message

    def advance(self, budget: float) -> bool:
        start = time.perf_counter()
        try:
            return self._advance(budget)
        finally:
            self.work += time.perf_counter() - start
            if not self.done and self.work > self.MAX_WORK:
                self._finish(False, "The targeting computer gave up. Try a different speed or date.")

    def _advance(self, budget: float) -> bool:
        deadline = time.perf_counter() + budget
        while not self.done:
            left = deadline - time.perf_counter()
            if left <= 0:
                break
            if self.stage in ("solve", "reaim"):
                if not self.solver.advance(left):
                    continue
                sols = self.solver.solutions
                if self.stage == "solve":
                    self.solutions = list(sols)
                if not sols:
                    if self.stage == "reaim" and not self.reaim_wide:
                        self._reaim(wide=True)
                    elif self.stage == "reaim" and self.full_solves < 2:
                        self._full_solve()
                    elif self.mass_changed:
                        self._finish(False, "A shot heavy enough to break it cannot be aimed "
                                            "onto it at this speed. Try a faster launch.")
                    else:
                        self._finish(False, "No direction hits at this speed and date. "
                                            "Try another speed, or wait for a launch window.")
                    continue
                if self.stage == "solve":
                    self.solution_index = 0
                    self.params.angle = sols[0].angle
                    # Size the shot from the solver's arrival speed right away,
                    # then re-aim for that mass (it bends the path).
                    if self.set_mass and not self.mass_changed:
                        need = required_mass(self.eph.mass[self.target], self.eph.radius[self.target],
                                             sols[0].v_rel)
                        if need is not None:
                            need = min(max(need, self.mass_range[0]), self.mass_range[1])
                            if abs(math.log(need / self.params.mass)) > math.log(1.03):
                                self.params.mass = need
                                self.mass_changed = True
                                self._reaim(wide=True)
                                continue
                else:
                    self.params.angle = min(sols, key=lambda x: abs(x.angle - self.params.angle)).angle
                self._predict()
                continue
            if not self.prediction.advance(left):
                continue
            pred = self.prediction
            self.rounds += 1
            if self.rounds > self.MAX_ROUNDS:
                self._finish(pred.kind == "hit" and pred.energy >= pred.U,
                             "" if pred.kind == "hit" else "Could not settle the aim. "
                             "Fine-tune with the arrow keys.")
                continue
            if pred.kind != "hit" or (self.set_mass and pred.zone not in ("direct", "bullseye")):
                self._reaim()
                continue
            if not self.set_mass:
                self._finish(True)
                continue
            M, R = self.eph.mass[self.target], self.eph.radius[self.target]
            need = required_mass(M, R, pred.v_imp)
            if need is None:
                self._finish(True, "Arriving too slowly: no mass can break it at this speed.")
                continue
            need = min(max(need, self.mass_range[0]), self.mass_range[1])
            if pred.energy >= pred.U and need / self.params.mass > 1 / 1.03:
                self._finish(True)              # breaks it, and no lighter shot would
                continue
            self.params.mass = need
            self.mass_changed = True
            self._predict()
        return self.done


# =============================================================================
# Debris: fragments of a destroyed body, on real orbits
# =============================================================================

class Debris:
    """Fragments of a shattered body, moving under the Sun's (and their old
    parent's) gravity.  Leapfrog, reversible, so time can run either way."""

    def __init__(self, eph: Ephemeris, body: int, t: float, pos, vel, v_spread: float,
                 n: int = 220, seed: int = 7):
        rng = np.random.default_rng(seed)
        ang = rng.uniform(0, 2 * math.pi, n)
        spd = v_spread * rng.uniform(0.25, 1.15, n) ** 1.5
        u = np.stack([np.cos(ang), np.sin(ang)], axis=1)
        self.r = np.asarray(pos, dtype=float) + u * eph.radius[body] * rng.uniform(0.5, 1.5, n)[:, None]
        self.v = np.asarray(vel, dtype=float) + u * spd[:, None]
        self.t = float(t)
        self.parent = BODIES[body].parent
        self.eph = eph
        self.color = BODIES[body].color
        self.size = rng.uniform(0.6, 1.8, n)

    def _acc(self, t):
        a = -G * BODIES[SUN].mass * self.r / (np.hypot(*self.r.T) ** 3)[:, None]
        if self.parent > 0 and self.eph.alive[self.parent]:
            p = self.eph.table().positions(t)[self.parent]
            d = p - self.r
            a += G * self.eph.mass[self.parent] * d / (np.hypot(*d.T) ** 3)[:, None]
        return a

    def advance_to(self, t: float) -> None:
        span = t - self.t
        if span == 0:
            return
        base = 0.05 * DAY if self.parent > 0 else 0.25 * DAY
        n = int(min(3000, max(1, math.ceil(abs(span) / base))))
        h = span / n
        for _ in range(n):
            self.v += 0.5 * h * self._acc(self.t)
            self.r += h * self.v
            self.t += h
            self.v += 0.5 * h * self._acc(self.t)
        self.t = t


class Runaway:
    """A planet knocked clean out of its orbit, flying free under the Sun's
    gravity (and its old parent's, for the Moon).  Leapfrog integration."""

    def __init__(self, eph: Ephemeris, body: int, t: float, pos, vel):
        self.eph, self.body = eph, body
        self.parent = BODIES[body].parent
        self.r = np.array(pos, dtype=float)
        self.v = np.array(vel, dtype=float)
        self.t = float(t)

    def _acc(self, t):
        a = -G * BODIES[SUN].mass * self.r / float(np.hypot(*self.r)) ** 3
        if self.parent > 0 and self.eph.alive[self.parent]:
            d = self.eph.table().positions(t)[self.parent] - self.r
            a = a + G * self.eph.mass[self.parent] * d / float(np.hypot(*d)) ** 3
        return a

    def advance_to(self, t: float) -> None:
        span = t - self.t
        if span <= 0:
            return
        base = 0.02 * DAY if self.parent > 0 else 0.5 * DAY
        n = int(min(4000, max(1, math.ceil(span / base))))
        h = span / n
        for _ in range(n):
            self.v += 0.5 * h * self._acc(self.t)
            self.r += h * self.v
            self.t += h
            self.v += 0.5 * h * self._acc(self.t)
        self.t = t


# =============================================================================
# Levels
# =============================================================================

@dataclass(frozen=True)
class Level:
    target: int
    blurb: str
    speed: float          # suggested launch speed [m/s]
    horizon: float        # how far ahead the targeting computer looks [s]
    stars: Tuple[int, int]  # scores for 2 and 3 stars (1 star = destroyed)


LEVELS: List[Level] = [
    Level(MOON, "Our neighbour, 384,000 km out. From Earth it looks big - but a heavy "
                "slug has to fight Earth's gravity the whole way.", 12.0e3, 120 * DAY, (1500, 3000)),
    Level(MARS, "The classic transfer. A launch window opens every 26 months - "
                "and one is open right now.", 13.0e3, 3.0 * YEAR, (1500, 3000)),
    Level(MERCURY, "Fall toward the Sun and let it speed your shot up. Small, fast "
                   "and hard to catch.", 16.0e3, 2.0 * YEAR, (1500, 3000)),
    Level(VENUS, "Earth's twin is heavy: breaking it takes a planet-sized slug. "
                 "Maybe launch it from somewhere other than Earth.", 20.0e3, 2.0 * YEAR, (1500, 3000)),
    Level(JUPITER, "The king: 10,000 times harder to break than Earth - but its gravity "
                   "pulls everything in at twice Earth's orbital speed.", 250.0e3, 6.0 * YEAR, (1500, 3000)),
    Level(SATURN, "Light for its size - a gas giant you could float in water. "
                  "Still a fortress.", 250.0e3, 10.0 * YEAR, (1500, 3000)),
    Level(URANUS, "An ice giant 19 AU away. A long trip unless you launch close.",
          250.0e3, 15.0 * YEAR, (1500, 3000)),
    Level(NEPTUNE, "The last giant, 30 AU out. Light takes four hours to get there.",
          250.0e3, 20.0 * YEAR, (1500, 3000)),
    Level(PLUTO, "A 1,200 km ball of ice 34 AU away. Easy to break - if you can "
                 "hit it.", 120.0e3, 25.0 * YEAR, (1500, 3000)),
]

SHOTS_PER_LEVEL = 5
SPEED_RANGE = (0.1e3, 1000.0e3)       # m/s
PREVIEW_FRACTION = 0.6                # the tracking line covers this much of the way
MASS_RANGE = (1e10, 1e28)             # kg
MAX_WAIT = 20 * YEAR                  # how far past the earliest date you may launch
COMPUTE_BUDGET = 0.007                # seconds of physics per frame (keeps 60+ fps)
PLANNER_BUDGET = 0.011                # while the targeting computer runs
FPS = 120


def stars_for(level: Level, score: int) -> int:
    if score <= 0:
        return 0
    return 1 + (score >= level.stars[0]) + (score >= level.stars[1])


# =============================================================================
# Saving
# =============================================================================

SAVE_DIR = os.path.join(os.path.expanduser("~"), ".planet_breaker")
SAVE_FILE = os.path.join(SAVE_DIR, "save.json")


class SaveData:
    def __init__(self):
        self.best: Dict[str, int] = {}
        self.sound = True
        self.load()

    def load(self):
        try:
            with open(SAVE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.best = {str(k): int(v) for k, v in data.get("best", {}).items()}
            self.sound = bool(data.get("sound", True))
        except Exception:
            pass

    def save(self):
        try:
            os.makedirs(SAVE_DIR, exist_ok=True)
            tmp = SAVE_FILE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"version": 1, "best": self.best, "sound": self.sound}, f, indent=1)
            os.replace(tmp, SAVE_FILE)
        except Exception:
            pass

    def record(self, level: Level, score: int) -> bool:
        name = BODIES[level.target].name
        if score > self.best.get(name, 0):
            self.best[name] = score
            self.save()
            return True
        return False

    def total_stars(self) -> int:
        return sum(stars_for(lv, self.best.get(BODIES[lv.target].name, 0)) for lv in LEVELS)


# =============================================================================
# Sound (synthesised, optional)
# =============================================================================

class Sounds:
    """A few procedurally generated effects.  Silently does nothing if the
    audio device is unavailable."""

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.sounds = {}
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(44100, -16, 2, 512)
            freq, size, channels = pygame.mixer.get_init()
            self._build(freq, size, channels)
        except Exception:
            self.sounds = {}

    def _build(self, sr, size, channels):
        rng = np.random.default_rng(3)

        def env(n, attack, decay):
            t = np.arange(n) / sr
            return np.minimum(1.0, t / max(attack, 1e-4)) * np.exp(-t / decay)

        def sweep(f0, f1, dur):
            n = int(sr * dur)
            f = np.linspace(f0, f1, n)
            return np.sin(2 * np.pi * np.cumsum(f) / sr)

        def brown(n):
            x = np.cumsum(rng.normal(0, 1, n))
            x -= np.convolve(x, np.ones(400) / 400, mode="same")
            return x / (np.max(np.abs(x)) + 1e-9)

        def make(x, vol):
            x = x / (np.max(np.abs(x)) + 1e-9) * vol
            if size == -16 or size == 16:
                data = (x * 32767).astype(np.int16)
            else:
                data = x.astype(np.float32)
            if channels >= 2:
                data = np.repeat(data[:, None], channels, axis=1)
            return pygame.sndarray.make_sound(np.ascontiguousarray(data))

        n = int(sr * 0.04)
        self.sounds["click"] = make(sweep(1400, 900, 0.04) * env(n, 0.001, 0.01), 0.25)
        n = int(sr * 0.9)
        x = sweep(110, 30, 0.9) * env(n, 0.002, 0.18) + 0.5 * rng.normal(0, 1, n) * env(n, 0.001, 0.05)
        x += 0.25 * brown(n) * np.sin(np.linspace(0, np.pi, n))
        self.sounds["launch"] = make(x, 0.7)
        n = int(sr * 3.2)
        x = brown(n) * env(n, 0.004, 0.8) + 0.8 * sweep(55, 22, 3.2) * env(n, 0.01, 1.0)
        self.sounds["boom"] = make(x, 0.9)
        n = int(sr * 0.6)
        x = sweep(140, 50, 0.6) * env(n, 0.002, 0.14) + 0.3 * brown(n) * env(n, 0.002, 0.1)
        self.sounds["thud"] = make(x, 0.6)
        n1 = int(sr * 0.22)
        x = np.concatenate([np.sin(2 * np.pi * 392 * np.arange(n1) / sr) * env(n1, 0.005, 0.12),
                            np.sin(2 * np.pi * 294 * np.arange(n1 * 2) / sr) * env(n1 * 2, 0.005, 0.2)])
        self.sounds["fail"] = make(x, 0.3)
        parts = []
        for f in (523.25, 659.25, 783.99, 1046.5):
            m = int(sr * 0.16)
            parts.append(np.sin(2 * np.pi * f * np.arange(m) / sr) * env(m, 0.004, 0.25))
        self.sounds["win"] = make(np.concatenate(parts), 0.3)

    def play(self, name: str):
        if self.enabled and name in self.sounds:
            try:
                self.sounds[name].play()
            except Exception:
                pass


# =============================================================================
# Look and feel
# =============================================================================

BG = (5, 7, 16)
PANEL = (14, 18, 34)
PANEL_EDGE = (50, 60, 98)
TEXT = (228, 233, 246)
DIM = (146, 156, 184)
FAINT = (92, 102, 132)
ACCENT = (96, 196, 255)
GOLD = (255, 200, 90)
GOOD = (110, 232, 150)
BAD = (255, 98, 98)
WARN = (255, 172, 82)
TRAJ_A = (96, 196, 255)
TRAJ_B = (255, 120, 220)

FONT_NAMES = "segoeui,helveticaneue,helvetica,arial,dejavusans,liberationsans,freesans"


def enable_hidpi() -> float:
    """Declare DPI awareness on Windows (crisp text at 125%/150% scaling);
    returns the display scale factor."""
    if sys.platform != "win32":
        return 1.0
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
        try:
            dpi = ctypes.windll.user32.GetDpiForSystem()
        except Exception:
            hdc = ctypes.windll.user32.GetDC(0)
            dpi = ctypes.windll.gdi32.GetDeviceCaps(hdc, 88)
            ctypes.windll.user32.ReleaseDC(0, hdc)
        return max(1.0, dpi / 96.0)
    except Exception:
        return 1.0


class UI:
    """Fonts, sizes and cached text rendering."""

    SIZES = {"tiny": 11, "small": 13, "body": 15, "h2": 18, "h1": 26, "big": 40, "title": 68}

    def __init__(self, scale: float):
        self.scale = scale
        self.fonts = {}
        self.cache: Dict[tuple, "pygame.Surface"] = {}
        self.panel_cache: Dict[tuple, "pygame.Surface"] = {}

    def px(self, v: float) -> int:
        return max(1, int(round(v * self.scale)))

    def font(self, size: str, bold: bool = False):
        key = (size, bold)
        f = self.fonts.get(key)
        if f is None:
            pts = self.px(self.SIZES[size])
            try:
                f = pygame.font.SysFont(FONT_NAMES, pts, bold=bold)
            except Exception:
                f = pygame.font.Font(None, int(pts * 1.3))
            self.fonts[key] = f
        return f

    def text(self, s: str, size: str = "body", color=TEXT, bold: bool = False):
        key = (s, size, color, bold)
        surf = self.cache.get(key)
        if surf is None:
            if len(self.cache) > 1500:
                self.cache.clear()
            surf = self.font(size, bold).render(s, True, color)
            self.cache[key] = surf
        return surf

    def blit(self, surf, s: str, pos, size="body", color=TEXT, bold=False, anchor="topleft"):
        img = self.text(s, size, color, bold)
        r = img.get_rect()
        setattr(r, anchor, (int(pos[0]), int(pos[1])))
        surf.blit(img, r)
        return r

    def blit_fit(self, surf, s: str, pos, width: int, size="body", color=TEXT, bold=False,
                 anchor="topleft"):
        """Like blit, but never wider than `width`: steps down to smaller
        type, then trims the end with an ellipsis."""
        order = ["h2", "body", "small", "tiny"]
        sizes = order[order.index(size):] if size in order else [size]
        for sz in sizes:
            if self.font(sz, bold).size(s)[0] <= width:
                return self.blit(surf, s, pos, sz, color, bold, anchor)
        sz = sizes[-1]
        t = s
        while len(t) > 1 and self.font(sz, bold).size(t + "...")[0] > width:
            t = t[:-1]
        return self.blit(surf, t.rstrip() + "...", pos, sz, color, bold, anchor)

    def wrap(self, s: str, size: str, width: int) -> List[str]:
        font = self.font(size)
        words, lines, cur = s.split(), [], ""
        for w in words:
            trial = (cur + " " + w).strip()
            if font.size(trial)[0] <= width or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return lines

    def veil(self, surf, rgba):
        """Full-screen translucent overlay (cached per size and colour)."""
        rgba = tuple(int(c) for c in rgba[:3]) + (int(rgba[3]) // 8 * 8,)
        key = ("veil", surf.get_size(), rgba)
        img = self.panel_cache.get(key)
        if img is None:
            if len(self.panel_cache) > 64:
                self.panel_cache.clear()
            img = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
            img.fill(rgba)
            self.panel_cache[key] = img
        surf.blit(img, (0, 0))

    def panel(self, surf, rect, color=PANEL, alpha=232, edge=PANEL_EDGE, radius=12):
        key = (rect.w, rect.h, color, alpha, edge, radius)
        img = self.panel_cache.get(key)
        if img is None:
            if len(self.panel_cache) > 64:
                self.panel_cache.clear()
            img = pygame.Surface((max(1, rect.w), max(1, rect.h)), pygame.SRCALPHA)
            r = self.px(radius)
            pygame.draw.rect(img, color + (alpha,), img.get_rect(), border_radius=r)
            if edge is not None:
                pygame.draw.rect(img, edge + (255,), img.get_rect(), 1, border_radius=r)
            self.panel_cache[key] = img
        surf.blit(img, rect.topleft)


def draw_star(surf, center, r, filled: bool, color=GOLD):
    pts = []
    for k in range(10):
        a = -math.pi / 2 + k * math.pi / 5
        rr = r if k % 2 == 0 else r * 0.45
        pts.append((center[0] + rr * math.cos(a), center[1] + rr * math.sin(a)))
    if filled:
        pygame.draw.polygon(surf, color, pts)
    else:
        pygame.draw.polygon(surf, (90, 90, 110), pts, 1)


def draw_stars(surf, ui: UI, center, n: int, size: float = 10.0, total: int = 3):
    r = ui.px(size)
    gap = r * 2.4
    x0 = center[0] - gap * (total - 1) / 2
    for k in range(total):
        draw_star(surf, (x0 + k * gap, center[1]), r, k < n)


def lerp_color(a, b, f):
    f = min(1.0, max(0.0, f))
    return tuple(int(a[i] + (b[i] - a[i]) * f) for i in range(3))


# -----------------------------------------------------------------------------
# Relatable units.  The player never sees kilograms or km/s: every mass and
# speed is shown as a multiple of something familiar.
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class RefUnit:
    key: str             # what you can type
    value: float         # SI value of one unit
    one: str             # label for 1 (e.g. "Moon")
    many: str            # label for several (e.g. "Moons")
    what: str            # explanation for the player
    aliases: Tuple[str, ...] = ()


MASS_REFS: List[RefUnit] = [
    RefUnit("pyramid", 6.0e9, "Great Pyramid", "Great Pyramids", "the Great Pyramid of Giza",
            ("pyramids",)),
    RefUnit("everest", 1.6e14, "Everest", "Everests", "Mount Everest", ("everests",)),
    RefUnit("phobos", 1.0659e16, "Phobos", "Phobos", "Phobos, Mars's little moon"),
    RefUnit("air", 5.15e18, "Earth atmosphere", "Earth atmospheres", "all the air around Earth",
            ("atmosphere", "atmospheres", "earth atmosphere", "earth atmospheres")),
    RefUnit("ocean", 1.4e21, "Earth ocean", "Earth oceans", "all the water in Earth's oceans",
            ("oceans", "earth ocean", "earth oceans", "earth's oceans")),
    RefUnit("moon", BODIES[MOON].mass, "Moon", "Moons", "our Moon", ("moons", "mmoon")),
    RefUnit("mars", BODIES[MARS].mass, "Mars", "Mars", "the planet Mars"),
    RefUnit("earth", BODIES[EARTH].mass, "Earth", "Earths", "the Earth", ("earths", "mearth", "me")),
    RefUnit("jupiter", BODIES[JUPITER].mass, "Jupiter", "Jupiters", "the planet Jupiter",
            ("jupiters", "mjup", "mj")),
    RefUnit("sun", BODIES[SUN].mass, "Sun", "Suns", "the Sun", ("suns", "msun")),
]

SPEED_REFS: List[RefUnit] = [
    RefUnit("jet", 250.0, "jet", "jet", "a passenger jet", ("jets", "plane", "airliner")),
    RefUnit("bullet", 1000.0, "bullet", "bullet", "a rifle bullet", ("bullets",)),
    RefUnit("iss", 7660.0, "ISS", "ISS", "the Space Station orbiting Earth", ("station",)),
    RefUnit("earth", 29780.0, "Earth's orbit", "Earth's orbit", "Earth's speed around the Sun",
            ("orbit",)),
    RefUnit("probe", 191700.0, "fastest probe", "fastest probe",
            "Parker Solar Probe, fastest thing ever built", ("parker", "probes")),
]

SUN_LUMINOSITY = 3.828e26        # W
DINO_IMPACT = 4.2e23             # J, the asteroid that ended the dinosaurs (~100 Tt TNT)
TSAR_BOMBA = 2.1e17              # J, the largest bomb ever detonated


SI_MASS = {"kg": 1.0, "t": 1e3, "tons": 1e3, "tonnes": 1e3}
SI_SPEED = {"km/s": 1e3, "kms": 1e3, "kmps": 1e3, "m/s": 1.0, "ms": 1.0}


def pick_unit(value: float, refs: List[RefUnit], current: Optional[str] = None) -> RefUnit:
    """The unit to show `value` in.  Normally the largest unit not more than
    2.5x the value (1.2x for speeds: "1.7 x ISS" reads better than "0.44 x
    Earth's orbit"), so numbers stay readable; a unit already in use is kept
    while the value stays within a generous window around it, so the unit
    does not flicker as a slider moves.  A unit the player typed sticks."""
    if current is not None:
        for i, u in enumerate(refs):
            if u.key == current:
                hi = refs[i + 1].value * 3 if i + 1 < len(refs) else math.inf
                if u.value / 10 <= value < hi:
                    return u
    best = refs[0]
    reach = 1.2 if refs is SPEED_REFS else 2.5
    for u in refs:
        if u.value <= reach * value:
            best = u
    return best


def fmt_ref(value: float, unit: RefUnit, digits: int = 4) -> str:
    x = value / unit.value
    if unit in SPEED_REFS:
        return f"{x:.{digits}g} x {unit.one}"
    return f"{x:.{digits}g} {unit.one if abs(x - 1) < 1e-9 else unit.many}"


def fmt_mass(kg: float, digits: int = 3, unit: Optional[str] = None) -> str:
    return fmt_ref(kg, pick_unit(kg, MASS_REFS, unit), digits)


def fmt_speed(ms: float, digits: int = 3, unit: Optional[str] = None) -> str:
    return fmt_ref(ms, pick_unit(ms, SPEED_REFS, unit), digits)


def fmt_energy(joules: float) -> str:
    """Energies as something you can picture."""
    if joules >= 0.5 * SUN_LUMINOSITY:
        return f"the Sun's output for {fmt_span(joules / SUN_LUMINOSITY, fine=True)}"
    if joules >= 0.5 * DINO_IMPACT:
        n = joules / DINO_IMPACT
        return f"{n:,.3g} dinosaur-killer impact{'s' if n >= 1.5 else ''}"
    n = joules / TSAR_BOMBA
    if n < 1:
        return f"{100 * n:.2g}% of the biggest bomb ever"
    return f"{n:,.3g} x the biggest bomb ever"


def parse_ref(text: str, refs: List[RefUnit], current: str,
              si_units: Dict[str, float]) -> Tuple[Optional[float], Optional[str]]:
    """Parse '2', '2 moons', '0.5 x earth', '3.2iss' (or SI like '12 km/s').
    A bare number is in the unit currently shown.  Returns (SI value, unit key)."""
    t = text.strip().lower().replace("\u00d7", "x").replace("*", " ")
    t = re.sub(r"\s+", " ", t)
    m = re.match(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)\s*(?:x\s*)?(.*)$", t)
    if not m:
        return None, None
    try:
        num = float(m.group(1))
    except ValueError:
        return None, None
    word = m.group(2).strip().rstrip(".")
    for prefix in ("the ", "a "):
        if word.startswith(prefix):
            word = word[len(prefix):]
    word = word.replace("'s", "").replace(" speed", "").replace(" orbit", "").strip()
    if word == "":
        unit = next(u for u in refs if u.key == current)
        return num * unit.value, unit.key
    for u in refs:
        names = {u.key, u.one.lower(), u.many.lower()} | set(u.aliases)
        if word in names or word.replace(" ", "") in names:
            return num * u.value, u.key
    compact = word.replace(" ", "")
    if compact in si_units:
        return num * si_units[compact], current
    return None, None


def fmt_dist(m: float) -> str:
    if not math.isfinite(m):
        return "-"
    if m >= 0.01 * AU:
        return f"{m / AU:,.3f} AU"
    return f"{m / 1000:,.0f} km"


def fmt_span(s: float, fine: bool = False) -> str:
    s = abs(s)
    if fine and s < 120:
        return f"{s:.3g} seconds"
    if s < 2 * 3600:
        return f"{s / 60:.0f} min"
    if s < 2 * DAY:
        return f"{s / 3600:.1f} h"
    if s < 2 * YEAR:
        return f"{s / DAY:.0f} days"
    return f"{s / YEAR:.1f} years"


def fmt_date(t: float) -> str:
    try:
        return t_to_date(t).strftime("%Y-%m-%d")
    except (OverflowError, ValueError):
        return "far future"


# =============================================================================
# Widgets
# =============================================================================

class Button:
    STYLES = {
        "normal": ((30, 37, 64), (44, 54, 92), TEXT),
        "primary": ((22, 104, 160), (34, 136, 204), (255, 255, 255)),
        "fire": ((178, 52, 52), (222, 72, 64), (255, 255, 255)),
        "ghost": ((18, 22, 40), (34, 42, 72), DIM),
    }

    def __init__(self, label: str, on_click: Callable[[], None], style: str = "normal",
                 hint: str = "", size: str = "body", hold: bool = False):
        self.label, self.on_click, self.style, self.hint, self.size = label, on_click, style, hint, size
        self.rect = pygame.Rect(0, 0, 0, 0)
        self.enabled = True
        self.visible = True
        self.hover = False
        self.pressed = False
        self.hold = hold          # active while held (no click)

    def handle(self, ev, app) -> bool:
        if not (self.visible and self.enabled):
            self.pressed = False
            return False
        if ev.type == pygame.MOUSEMOTION:
            self.hover = self.rect.collidepoint(ev.pos)
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and self.rect.collidepoint(ev.pos):
            self.pressed = True
            if not self.hold:
                app.sounds.play("click")
            return True
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1 and self.pressed:
            self.pressed = False
            if not self.hold and self.rect.collidepoint(ev.pos):
                self.on_click()
            return True
        return False

    def draw(self, surf, ui: UI):
        if not self.visible or self.rect.w <= 0:
            return
        base, hover, fg = self.STYLES[self.style]
        if not self.enabled:
            base, hover, fg = (24, 28, 44), (24, 28, 44), FAINT
        col = hover if (self.hover or self.pressed) else base
        pygame.draw.rect(surf, col, self.rect, border_radius=ui.px(7))
        if self.style == "normal" and self.enabled:
            pygame.draw.rect(surf, (60, 72, 116), self.rect, 1, border_radius=ui.px(7))
        bold = self.style in ("primary", "fire")
        if self.hint:
            img = ui.text(self.label, self.size, fg, bold)
            hint = ui.text(self.hint, "tiny", lerp_color(fg, col, 0.35))
            total = img.get_width() + ui.px(8) + hint.get_width()
            x = self.rect.centerx - total // 2
            surf.blit(img, img.get_rect(midleft=(x, self.rect.centery)))
            surf.blit(hint, hint.get_rect(midleft=(x + img.get_width() + ui.px(8), self.rect.centery + 1)))
        else:
            img = ui.text(self.label, self.size, fg, bold)
            surf.blit(img, img.get_rect(center=self.rect.center))


class Slider:
    """A horizontal slider over [lo, hi], logarithmic by default."""

    def __init__(self, lo: float, hi: float, value: float, on_change: Callable[[float], None],
                 log: bool = True):
        self.lo, self.hi, self.log = lo, hi, log
        self.value = value
        self.on_change = on_change
        self.rect = pygame.Rect(0, 0, 0, 0)
        self.dragging = False
        self.hover = False

    def _frac(self, v):
        if self.log:
            return (math.log(v) - math.log(self.lo)) / (math.log(self.hi) - math.log(self.lo))
        return (v - self.lo) / (self.hi - self.lo)

    def _value(self, f):
        f = min(1.0, max(0.0, f))
        if self.log:
            return math.exp(math.log(self.lo) + f * (math.log(self.hi) - math.log(self.lo)))
        return self.lo + f * (self.hi - self.lo)

    def _set_from_x(self, x):
        f = (x - self.rect.x) / max(1, self.rect.w)
        self.on_change(self._value(f))

    def handle(self, ev, app) -> bool:
        hit = self.rect.inflate(app.ui.px(8), app.ui.px(14))
        if ev.type == pygame.MOUSEMOTION:
            self.hover = hit.collidepoint(ev.pos)
            if self.dragging:
                self._set_from_x(ev.pos[0])
                return True
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and hit.collidepoint(ev.pos):
            self.dragging = True
            self._set_from_x(ev.pos[0])
            return True
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1 and self.dragging:
            self.dragging = False
            return True
        elif ev.type == pygame.MOUSEWHEEL and self.hover:
            fine = pygame.key.get_mods() & pygame.KMOD_SHIFT
            step = 0.002 if fine else 0.02
            self.on_change(self._value(self._frac(self.value) + step * ev.y))
            return True
        return False

    def draw(self, surf, ui: UI, color=ACCENT):
        r = self.rect
        cy = r.centery
        pygame.draw.line(surf, (44, 52, 86), (r.x, cy), (r.right, cy), ui.px(4))
        f = min(1.0, max(0.0, self._frac(self.value)))
        x = r.x + f * r.w
        pygame.draw.line(surf, color, (r.x, cy), (int(x), cy), ui.px(4))
        rad = ui.px(8 if (self.hover or self.dragging) else 7)
        pygame.draw.circle(surf, (240, 244, 255), (int(x), cy), rad)
        pygame.draw.circle(surf, color, (int(x), cy), rad, ui.px(2))


class Dial:
    """Aim dial: shows (and sets, by dragging) the launch direction as it
    appears on the map, with prograde / sunward markers."""

    def __init__(self, on_change: Callable[[float], None]):
        self.on_change = on_change          # receives a WORLD angle
        self.rect = pygame.Rect(0, 0, 0, 0)
        self.dragging = False

    def _angle_at(self, pos):
        dx = pos[0] - self.rect.centerx
        dy = pos[1] - self.rect.centery
        return math.atan2(-dy, dx)

    def handle(self, ev, app) -> bool:
        inside = self.rect.collidepoint(ev.pos) if hasattr(ev, "pos") else False
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and inside:
            self.dragging = True
            self.on_change(self._angle_at(ev.pos))
            return True
        if ev.type == pygame.MOUSEMOTION and self.dragging:
            self.on_change(self._angle_at(ev.pos))
            return True
        if ev.type == pygame.MOUSEBUTTONUP and ev.button == 1 and self.dragging:
            self.dragging = False
            return True
        return False

    def draw(self, surf, ui: UI, world_angle: float, prograde: float, sun_angle: float):
        c = self.rect.center
        R = self.rect.w // 2
        pygame.draw.circle(surf, (20, 26, 48), c, R)
        pygame.draw.circle(surf, (58, 70, 112), c, R, 1)
        for k in range(36):
            a = k * math.pi / 18
            r0 = R - (ui.px(7) if k % 9 == 0 else ui.px(3))
            pygame.draw.line(surf, (70, 82, 124), (c[0] + r0 * math.cos(a), c[1] - r0 * math.sin(a)),
                             (c[0] + (R - 1) * math.cos(a), c[1] - (R - 1) * math.sin(a)), 1)

        def mark(a, color, label):
            p = (c[0] + (R - ui.px(14)) * math.cos(a), c[1] - (R - ui.px(14)) * math.sin(a))
            pygame.draw.circle(surf, color, (int(p[0]), int(p[1])), ui.px(3))
            img = ui.text(label, "tiny", color)
            q = (c[0] + (R + ui.px(11)) * math.cos(a), c[1] - (R + ui.px(11)) * math.sin(a))
            surf.blit(img, img.get_rect(center=(int(q[0]), int(q[1]))))
        mark(prograde, GOOD, "prograde")
        mark(sun_angle, GOLD, "Sun")
        tip = (c[0] + (R - ui.px(4)) * math.cos(world_angle), c[1] - (R - ui.px(4)) * math.sin(world_angle))
        pygame.draw.line(surf, ACCENT, c, tip, ui.px(3))
        pygame.draw.circle(surf, ACCENT, (int(tip[0]), int(tip[1])), ui.px(4))
        pygame.draw.circle(surf, (230, 236, 250), c, ui.px(4))


_QTY = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)([a-z/]*)$")
SPEED_UNITS = {"": 1e3, "km/s": 1e3, "kms": 1e3, "km": 1e3, "m/s": 1.0, "ms": 1.0}
MASS_UNITS = {"": 1.0, "kg": 1.0, "t": 1e3,
              "mmoon": BODIES[MOON].mass, "moon": BODIES[MOON].mass,
              "mearth": BODIES[EARTH].mass, "me": BODIES[EARTH].mass, "earth": BODIES[EARTH].mass,
              "mjup": BODIES[JUPITER].mass, "mj": BODIES[JUPITER].mass, "jupiter": BODIES[JUPITER].mass,
              "msun": BODIES[SUN].mass, "sun": BODIES[SUN].mass}


def parse_quantity(text: str, units: Dict[str, float], default: str = "") -> Optional[float]:
    """Parse '12.5', '12.5 km/s', '5e22', '0.3 Mearth' ... into SI units (None if invalid)."""
    t = text.strip().lower().replace(" ", "")
    if t.endswith(default.lower().replace(" ", "")) and default and _QTY.match(t) is None:
        t = t[: -len(default)]
    m = _QTY.match(t)
    if not m or m.group(2) not in units:
        return None
    v = float(m.group(1)) * units[m.group(2)]
    return v if math.isfinite(v) else None


class TextField:
    """A box showing a value; click it to type an exact one.

    While editing it takes every key (so typing never triggers shortcuts):
    Enter accepts, Esc cancels, Tab accepts and moves on.  The first key
    typed replaces the whole value.
    """

    ALLOWED = set("0123456789.+-/ abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")

    def __init__(self, display: Callable[[], str], commit: Callable[[str], Optional[str]]):
        self.display, self.commit = display, commit
        self.rect = pygame.Rect(0, 0, 0, 0)
        self.editing = False
        self.buffer = ""
        self.fresh = False

    def begin(self):
        self.editing = True
        self.buffer = self.display()
        self.fresh = True

    def cancel(self):
        self.editing = False

    def finish(self) -> Optional[str]:
        self.editing = False
        text = self.buffer.strip()
        return self.commit(text) if text else None

    def key(self, ev) -> Optional[str]:
        k = ev.key
        if k in (pygame.K_RETURN, pygame.K_KP_ENTER):
            return "done"
        if k == pygame.K_ESCAPE:
            return "cancel"
        if k == pygame.K_TAB:
            return "next"
        if k == pygame.K_BACKSPACE:
            self.buffer = "" if self.fresh else self.buffer[:-1]
            self.fresh = False
            return None
        ch = getattr(ev, "unicode", "") or ""
        if len(ch) == 1 and ch in self.ALLOWED:
            self.buffer = ch if self.fresh else (self.buffer + ch)[:28]
            self.fresh = False
        return None

    def draw(self, surf, ui: UI):
        r = self.rect
        pygame.draw.rect(surf, (32, 40, 72) if self.editing else (20, 26, 48), r, border_radius=ui.px(5))
        pygame.draw.rect(surf, ACCENT if self.editing else (58, 70, 112), r, 1, border_radius=ui.px(5))
        text = self.buffer if self.editing else self.display()
        pad = ui.px(7)
        bold = not self.editing
        size = "body"
        for size in ("body", "small", "tiny"):          # shrink to fit rather than cut off
            if ui.font(size, bold).size(text)[0] <= r.w - 2 * pad:
                break
        img = ui.text(text, size, TEXT if self.editing else ACCENT, bold=bold)
        tr = img.get_rect(midright=(r.right - pad, r.centery))
        if self.editing and self.fresh:
            pygame.draw.rect(surf, (40, 90, 140), tr.inflate(ui.px(4), 0))
        if tr.x < r.x + pad:                      # long text: show its right end
            area = pygame.Rect(tr.w - (r.w - 2 * pad), 0, r.w - 2 * pad, tr.h)
            surf.blit(img, (r.x + pad, tr.y), area)
        else:
            surf.blit(img, tr)
        if self.editing and int(time.monotonic() * 2) % 2 == 0:
            x = min(r.right - pad + 1, tr.right + 1)
            pygame.draw.line(surf, TEXT, (x, r.y + ui.px(5)), (x, r.bottom - ui.px(5)), 1)


class KeyRepeat:
    """Our own key-repeat for adjustment keys (so FIRE never auto-repeats)."""

    def __init__(self, delay=0.32, interval=0.035):
        self.delay, self.interval = delay, interval
        self.held: Dict[int, float] = {}

    def update(self, dt, keys, watched) -> List[int]:
        fired = []
        for k in watched:
            if keys[k]:
                t = self.held.get(k)
                if t is None:
                    self.held[k] = 0.0
                    fired.append(k)
                else:
                    t += dt
                    if t >= self.delay:
                        n = int((t - self.delay) / self.interval) - int((t - dt - self.delay) / self.interval) \
                            if t - dt >= self.delay else 1
                        fired += [k] * max(0, min(n, 4))
                    self.held[k] = t
            else:
                self.held.pop(k, None)
        return fired


# =============================================================================
# Camera and drawing the solar system
# =============================================================================

class Camera:
    """World (m, y up) <-> screen (px, y down) inside a viewport rect, with
    smooth animated moves."""

    MIN_SCALE, MAX_SCALE = 1e-14, 1e-3

    def __init__(self, rect):
        self.rect = pygame.Rect(rect)
        self.center = np.zeros(2)
        self.scale = 1e-9
        self.goal_center = self.center.copy()
        self.goal_scale = self.scale
        self.shake = 0.0
        self._offset = (0.0, 0.0)

    def to_screen(self, pts) -> np.ndarray:
        pts = np.asarray(pts, dtype=float)
        cx = self.rect.centerx + self._offset[0]
        cy = self.rect.centery + self._offset[1]
        x = cx + (pts[..., 0] - self.center[0]) * self.scale
        y = cy - (pts[..., 1] - self.center[1]) * self.scale
        return np.stack([x, y], axis=-1)

    def to_world(self, sx, sy) -> np.ndarray:
        return np.array([self.center[0] + (sx - self.rect.centerx) / self.scale,
                         self.center[1] - (sy - self.rect.centery) / self.scale])

    def frame(self, points, margin: float = 0.14, min_half: float = 1e6, snap: bool = False):
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        half = np.maximum((hi - lo) / 2, min_half)
        sx = self.rect.w * (1 - 2 * margin) / (2 * half[0])
        sy = self.rect.h * (1 - 2 * margin) / (2 * half[1])
        self.goal_center = (lo + hi) / 2
        self.goal_scale = float(np.clip(min(sx, sy), self.MIN_SCALE, self.MAX_SCALE))
        if snap:
            self.center = self.goal_center.copy()
            self.scale = self.goal_scale

    def update(self, dt: float, rate: float = 5.0):
        k = 1.0 - math.exp(-rate * dt)
        self.center = self.center + (self.goal_center - self.center) * k
        self.scale = math.exp(math.log(self.scale) + (math.log(self.goal_scale) - math.log(self.scale)) * k)
        if self.shake > 0.05:
            a = self.shake
            self._offset = (random.uniform(-a, a), random.uniform(-a, a))
            self.shake *= math.exp(-6.0 * dt)
        else:
            self._offset = (0.0, 0.0)

    def zoom_at(self, factor: float, sx: float, sy: float):
        w = self.to_world(sx, sy)
        self.scale = float(np.clip(self.scale * factor, self.MIN_SCALE, self.MAX_SCALE))
        self.center = np.array([w[0] - (sx - self.rect.centerx) / self.scale,
                                w[1] + (sy - self.rect.centery) / self.scale])
        self.goal_center, self.goal_scale = self.center.copy(), self.scale

    def pan(self, dx: float, dy: float):
        self.center = self.center + np.array([-dx / self.scale, dy / self.scale])
        self.goal_center, self.goal_scale = self.center.copy(), self.scale


def clip_segments(pts: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> List[np.ndarray]:
    """Clip a polyline to a rectangle (Liang-Barsky on every segment at once).

    Returns the visible runs.  Segments that cross the rectangle are cut at
    its edges rather than dropped, so a line between two far off-screen
    points still shows where it passes through the view."""
    p, q = pts[:-1], pts[1:]
    d = q - p
    t0 = np.zeros(len(d))
    t1 = np.ones(len(d))
    ok = np.isfinite(d).all(axis=1) & np.isfinite(p).all(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        for dd, pp, lo, hi in ((d[:, 0], p[:, 0], x0, x1), (d[:, 1], p[:, 1], y0, y1)):
            zero = np.abs(dd) < 1e-12
            ok &= ~zero | ((pp >= lo) & (pp <= hi))
            ta = (lo - pp) / dd
            tb = (hi - pp) / dd
            tmin = np.where(zero, -np.inf, np.minimum(ta, tb))
            tmax = np.where(zero, np.inf, np.maximum(ta, tb))
            t0 = np.maximum(t0, tmin)
            t1 = np.minimum(t1, tmax)
    ok &= t0 <= t1
    idx = np.flatnonzero(ok)
    if idx.size == 0:
        return []
    a = p[idx] + t0[idx, None] * d[idx]
    b = p[idx] + t1[idx, None] * d[idx]
    runs: List[np.ndarray] = []
    cur = [a[0], b[0]]
    for k in range(1, len(idx)):
        joined = idx[k] == idx[k - 1] + 1 and t1[idx[k - 1]] >= 1.0 and t0[idx[k]] <= 0.0
        if joined:
            cur.append(b[k])
        else:
            runs.append(np.array(cur))
            cur = [a[k], b[k]]
    runs.append(np.array(cur))
    return runs


def draw_polyline(surf, pts, color, width: int = 1, clip=None):
    """Draw a polyline of screen points, clipped to the surface (so huge
    off-screen coordinates never reach pygame, and nothing visible is lost)."""
    if len(pts) < 2:
        return
    w, h = surf.get_size()
    m = 8
    pts = np.asarray(pts, dtype=float)
    lo, hi = pts.min(axis=0), pts.max(axis=0)          # NaN-aware fast paths
    if np.isfinite(lo).all():
        if hi[0] < -m or lo[0] > w + m or hi[1] < -m or lo[1] > h + m:
            return                                      # entirely off screen
        if lo[0] >= -m and hi[0] <= w + m and lo[1] >= -m and hi[1] <= h + m:
            if width <= 1:                              # entirely on screen
                pygame.draw.aalines(surf, color, False, pts.tolist())
            else:
                pygame.draw.lines(surf, color, False, pts.tolist(), width)
            return
    for run in clip_segments(pts, -m, -m, w + m, h + m):
        if len(run) < 2:
            continue
        if width <= 1:
            pygame.draw.aalines(surf, color, False, run.tolist())
        else:
            pygame.draw.lines(surf, color, False, run.tolist(), width)


def orbit_screen_points(eph: "Ephemeris", body: int, t: float, cam: "Camera", origin) -> Optional[np.ndarray]:
    """Screen points of a body's orbit, accurate at any zoom.

    Starting from a coarse ellipse, the on-screen stretches are repeatedly
    subdivided in eccentric anomaly (off-screen stretches are dropped) until
    every visible segment is at most a few pixels long.  The curve uses the
    elements of time t, so it runs exactly through the body.  Separate
    pieces are split by NaN rows (draw_polyline breaks the line there)."""
    r = cam.rect
    x0, x1, y0, y1 = r.x - 20, r.right + 20, r.y - 20, r.bottom + 20
    Es = np.linspace(0.0, 2.0 * math.pi, 361)
    scr = None
    for _ in range(8):
        rel = eph.orbit_points(body, t, Es)
        if rel is None:
            return None
        scr = cam.to_screen(rel + origin)
        p, q = scr[:-1], scr[1:]
        length = np.hypot(*(q - p).T)
        pad = 0.35 * length
        with np.errstate(invalid="ignore"):
            vis = ((np.maximum(p[:, 0], q[:, 0]) + pad >= x0) & (np.minimum(p[:, 0], q[:, 0]) - pad <= x1)
                   & (np.maximum(p[:, 1], q[:, 1]) + pad >= y0) & (np.minimum(p[:, 1], q[:, 1]) - pad <= y1))
        vis &= np.isfinite(length)
        idx = np.flatnonzero(vis)
        if idx.size == 0:
            return None
        if length[idx].max() <= 6.0 and idx.size == len(length):
            return scr
        if length[idx].max() <= 6.0:
            break
        # Subdivide every visible segment (vectorised); close each run of
        # neighbouring segments with its end point and a NaN break.
        n = np.clip(np.ceil(length[idx] / 5.0), 1, 200).astype(int)
        end = np.ones(len(idx), dtype=bool)
        end[:-1] = idx[1:] != idx[:-1] + 1
        cnt = n + 2 * end
        seg = np.repeat(np.arange(len(idx)), cnt)
        pos = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        e0, e1 = Es[idx][seg], Es[idx + 1][seg]
        Es = e0 + (e1 - e0) * pos / n[seg]
        Es[pos == n[seg] + 1] = np.nan
    # Final pass: keep only the visible pieces.
    rel = eph.orbit_points(body, t, Es)
    scr = cam.to_screen(rel + origin)
    return scr


def body_px(ui: UI, body: int, radius_m: float, scale: float) -> float:
    """On-screen radius: logarithmically exaggerated, never smaller than true."""
    exag = (2.2 + 2.4 * max(0.0, math.log10(radius_m / 1e6))) * ui.scale
    if body == SUN:
        exag = 11.0 * ui.scale
    return max(exag, radius_m * scale)


class WorldView:
    """Draws stars, orbits, the Sun and planets for a camera and a time."""

    def __init__(self, app):
        self.app = app
        self.stars = None
        self.glow = {}
        self.orbits = {}

    def _starfield(self, size):
        if self.stars is not None and self.stars.get_size() == size:
            return self.stars
        surf = pygame.Surface(size)
        surf.fill(BG)
        rng = random.Random(11)
        w, h = size
        # A faint band, then stars.
        for _ in range(w * h // 1800):
            x, y = rng.randrange(w), rng.randrange(h)
            band = math.exp(-((y - h * 0.55 - (x - w / 2) * 0.25) / (h * 0.18)) ** 2)
            b = int(rng.uniform(40, 120) + 110 * band * rng.random())
            tint = rng.choice([(1, 1, 1), (1, 0.92, 0.82), (0.82, 0.9, 1)])
            surf.set_at((x, y), tuple(min(255, int(b * c)) for c in tint))
        for _ in range(w * h // 40000):
            x, y = rng.randrange(1, w - 1), rng.randrange(1, h - 1)
            pygame.draw.circle(surf, (210, 220, 255), (x, y), 1)
        self.stars = surf
        return surf

    def _sun_glow(self, r: int):
        r = max(4, min(220, int(r) // 2 * 2))
        img = self.glow.get(r)
        if img is None:
            size = r * 6
            img = pygame.Surface((size, size), pygame.SRCALPHA)
            for k in range(16, 0, -1):
                rr = r + 2 * r * k / 16
                a = int(3 + 60 * (1 - k / 16) ** 1.6)
                pygame.draw.circle(img, (255, 186, 70, a), (size // 2, size // 2), int(rr))
            self.glow[r] = img
        return img

    def _orbit(self, eph: Ephemeris, body: int, t: float):
        key = (eph.version, body, int(t // (15 * DAY)))
        pts = self.orbits.get(key)
        if pts is None:
            if len(self.orbits) > 200:
                self.orbits.clear()
            pts = eph.orbit_polyline(body, t, 360)
            self.orbits[key] = pts
        return pts

    def draw(self, surf, cam: Camera, eph: Ephemeris, t: float, target: int = -1,
             labels: bool = True, highlight_alpha: float = 1.0, offsets: Optional[np.ndarray] = None):
        """offsets: how far each body has been pulled off its orbit right now
        (the bodies are drawn there; their orbit lines stay put)."""
        ui = self.app.ui
        surf.blit(self._starfield(surf.get_size()), (0, 0))
        clip = surf.get_clip()
        surf.set_clip(cam.rect)
        P = eph.positions(t)
        scr = cam.to_screen(P if offsets is None else P + offsets)
        # Orbits (drawn exactly through each body, at any zoom).
        k_emb = eph.mass[MOON] / (eph.mass[EARTH] + eph.mass[MOON])
        for b in range(1, N_BODIES):
            if not eph.alive[b]:
                continue
            parent = BODIES[b].parent
            origin = P[parent]
            if b == EARTH and eph.alive[MOON]:
                # Earth's line is the Earth-Moon barycentre's orbit; shift it so it
                # runs through Earth itself.
                origin = origin - k_emb * (P[MOON] - P[EARTH])
            k = _EMB if b == EARTH else ORBIT_OF_BODY.get(b)
            if k is None or float(eph._elements(t)[0][k]) * cam.scale < 6:
                continue
            key = (id(eph), eph.version, b, t, cam.scale, float(cam.center[0]), float(cam.center[1]),
                   cam._offset, tuple(cam.rect), float(origin[0]), float(origin[1]))
            pts = self.orbits.get(key)
            if pts is None:
                if len(self.orbits) > 64:
                    self.orbits.clear()
                pts = orbit_screen_points(eph, b, t, cam, origin)
                self.orbits[key] = pts
            if pts is None:
                continue
            col = lerp_color(BG, BODIES[b].color, 0.55 if b == target else 0.28)
            draw_polyline(surf, pts, col)
        # Bodies.
        drawn_labels = []
        w, h = surf.get_size()
        for b in range(N_BODIES):
            if not eph.alive[b]:
                continue
            x, y = scr[b]
            r = body_px(ui, b, eph.radius[b], cam.scale)
            if abs(x - w / 2) > w / 2 + 3 * r + 40 or abs(y - h / 2) > h / 2 + 3 * r + 40:
                continue
            if b == MOON and eph.alive[EARTH]:
                re = body_px(ui, EARTH, eph.radius[EARTH], cam.scale)
                if math.hypot(x - scr[EARTH, 0], y - scr[EARTH, 1]) < re + r + 2:
                    continue
            ix, iy, ir = int(x), int(y), max(1, int(r))
            if b == SUN and ir < 1500:
                g = self._sun_glow(ir)
                surf.blit(g, g.get_rect(center=(ix, iy)))
            if b == SATURN:
                pygame.draw.circle(surf, (196, 180, 140), (ix, iy), int(ir * 2.0), max(1, int(ir * 0.32)))
            pygame.draw.circle(surf, BODIES[b].color, (ix, iy), ir)
            if ir >= 6 and b != SUN:      # a little shading for a sense of volume
                sun_dir = scr[SUN] - scr[b]
                n = math.hypot(*sun_dir) or 1.0
                off = (-sun_dir[0] / n * ir * 0.35, -sun_dir[1] / n * ir * 0.35)
                shade = lerp_color(BODIES[b].color, BG, 0.45)
                pygame.draw.circle(surf, shade, (int(ix + off[0]), int(iy + off[1])), int(ir * 0.82))
                pygame.draw.circle(surf, BODIES[b].color, (ix, iy), ir, max(1, ir // 6))
            if b == target:
                pulse = 0.5 + 0.5 * math.sin(time.monotonic() * 4)
                rr = ir + ui.px(9 + 3 * pulse)
                col = lerp_color(BG, BAD, highlight_alpha)
                for k in range(4):
                    a0 = k * math.pi / 2 + math.pi / 4
                    pygame.draw.arc(surf, col, pygame.Rect(ix - rr, iy - rr, 2 * rr, 2 * rr),
                                    a0 - 0.45, a0 + 0.45, ui.px(2))
            if labels and b != SUN:
                lx, ly = x + r + ui.px(5), y - r - ui.px(13)
                if all(abs(lx - a) > ui.px(60) or abs(ly - c) > ui.px(14) for a, c in drawn_labels):
                    col = BAD if b == target else DIM
                    ui.blit(surf, BODIES[b].name, (lx, ly), "small", col, bold=(b == target))
                    drawn_labels.append((lx, ly))
        surf.set_clip(clip)
        return scr


# =============================================================================
# Visual effects
# =============================================================================

class Explosion:
    """Screen-space burst anchored to a world point that keeps moving
    (the centre of mass of the debris)."""

    def __init__(self, ui: UI, color, big: bool = True, seed: int = 1):
        rng = np.random.default_rng(seed)
        n = 320 if big else 60
        ang = rng.uniform(0, 2 * math.pi, n)
        spd = rng.uniform(40, 560 if big else 180, n) * ui.scale
        self.v = np.stack([np.cos(ang), np.sin(ang)], 1) * spd[:, None]
        self.p = np.zeros((n, 2))
        self.life = rng.uniform(0.8, 2.8 if big else 1.0, n)
        self.age = 0.0
        self.size = rng.uniform(1.0, 3.2, n) * ui.scale
        hot = np.array([[255, 250, 220], [255, 200, 90], [255, 120, 40]])
        pick = rng.integers(0, 3, n)
        base = np.array(color, dtype=float)
        mix = rng.uniform(0, 1, n)[:, None]
        self.col = hot[pick] * (1 - mix * 0.6) + base * mix * 0.6
        self.big = big
        self.ui = ui

    @property
    def done(self) -> bool:
        return self.age > float(self.life.max()) + 0.2

    def update(self, dt: float):
        self.age += dt
        self.p += self.v * dt
        self.v *= math.exp(-1.4 * dt)

    def draw(self, surf, anchor):
        ui = self.ui
        ax, ay = anchor
        if self.big and self.age < 1.8:          # shockwave ring
            f = self.age / 1.8
            r = int(ui.px(10) + ui.px(420) * (1 - (1 - f) ** 2))
            col = lerp_color((255, 230, 180), BG, f)
            pygame.draw.circle(surf, col, (int(ax), int(ay)), r, max(1, ui.px(3 * (1 - f) + 1)))
        alive = self.age < self.life
        if not alive.any():
            return
        frac = (self.age / self.life)[alive]
        cols = self.col[alive] * (1 - frac[:, None]) + np.array(BG) * frac[:, None]
        pts = self.p[alive]
        sizes = self.size[alive] * (1.2 - 0.6 * frac)
        for (x, y), c, s in zip(pts, cols, sizes):
            pygame.draw.circle(surf, (int(c[0]), int(c[1]), int(c[2])), (int(ax + x), int(ay + y)),
                               max(1, int(s)))


class Banner:
    """A big message that fades in and out over the map."""

    def __init__(self, title: str, sub: str = "", color=TEXT, duration: float = 3.0):
        self.title, self.sub, self.color = title, sub, color
        self.duration = duration
        self.age = 0.0

    @property
    def done(self) -> bool:
        return self.age >= self.duration

    def draw(self, surf, ui: UI, center):
        a = min(1.0, self.age / 0.25, (self.duration - self.age) / 0.5)
        if a <= 0:
            return
        col = lerp_color(BG, self.color, a)
        ui.blit(surf, self.title, center, "big", col, bold=True, anchor="center")
        if self.sub:
            ui.blit(surf, self.sub, (center[0], center[1] + ui.px(36)), "h2",
                    lerp_color(BG, TEXT, a), anchor="center")


# =============================================================================
# Scenes
# =============================================================================

class Scene:
    def __init__(self, app):
        self.app = app

    def layout(self):
        pass

    def handle(self, ev):
        pass

    def update(self, dt: float):
        pass

    def draw(self, surf):
        pass


class TitleScene(Scene):
    """Title screen over a live, slowly turning solar system."""

    def __init__(self, app):
        super().__init__(app)
        self.eph = Ephemeris()
        self.t = EPOCH_T
        self.cam = Camera(app.screen.get_rect())
        self.buttons = [
            Button("PLAY", lambda: app.goto(LevelSelectScene(app)), "primary", size="h2"),
            Button("HOW TO PLAY", lambda: app.show_help(), "normal", size="h2"),
            Button("QUIT", app.quit, "ghost", size="h2"),
        ]
        self.layout()

    def layout(self):
        ui = self.app.ui
        r = self.app.screen.get_rect()
        self.cam.rect = r
        self.cam.frame([[-6 * AU, -6 * AU], [6 * AU, 6 * AU]], margin=0.02, snap=True)
        bw, bh = ui.px(260), ui.px(50)
        y = r.centery + ui.px(30)
        for b in self.buttons:
            b.rect = pygame.Rect(r.centerx - bw // 2, y, bw, bh)
            y += bh + ui.px(14)

    def handle(self, ev):
        for b in self.buttons:
            if b.handle(ev, self.app):
                return
        if ev.type == pygame.KEYDOWN:
            if ev.key in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_KP_ENTER):
                self.app.goto(LevelSelectScene(self.app))
            elif ev.key == pygame.K_ESCAPE:
                self.app.quit()
            elif ev.key in (pygame.K_h, pygame.K_F1):
                self.app.show_help()

    def update(self, dt):
        self.t += 25 * DAY * dt

    def draw(self, surf):
        ui = self.app.ui
        self.app.world.draw(surf, self.cam, self.eph, self.t, labels=False)
        r = surf.get_rect()
        ui.veil(surf, (5, 7, 16, 120))
        ui.blit(surf, "PLANET BREAKER", (r.centerx, r.centery - ui.px(120)), "title", TEXT, True, "center")
        ui.blit(surf, "Real orbits. Real gravity. Break the solar system.",
                (r.centerx, r.centery - ui.px(62)), "h2", DIM, anchor="center")
        for b in self.buttons:
            b.draw(surf, ui)
        stars = self.app.save.total_stars()
        if stars:
            draw_star(surf, (r.centerx - ui.px(36), r.bottom - ui.px(70)), ui.px(11), True)
            ui.blit(surf, f"{stars} / {3 * len(LEVELS)}", (r.centerx - ui.px(18), r.bottom - ui.px(70)),
                    "h2", GOLD, True, "midleft")
        ui.blit(surf, "Planet positions: JPL orbital elements for " + GAME_EPOCH.strftime("%d %B %Y") +
                "  -  Shots integrated through the gravity of every planet",
                (r.centerx, r.bottom - ui.px(30)), "small", FAINT, anchor="center")


class LevelSelectScene(Scene):
    def __init__(self, app):
        super().__init__(app)
        self.cards: List[Tuple[pygame.Rect, int]] = []
        self.hover = -1
        self.back = Button("BACK", lambda: app.goto(TitleScene(app)), "ghost", hint="Esc")
        self.layout()

    def layout(self):
        ui = self.app.ui
        r = self.app.screen.get_rect()
        cols = 3
        cw = min(ui.px(330), (r.w - ui.px(120)) // cols)
        ch = ui.px(170)
        gap = ui.px(18)
        total_w = cols * cw + (cols - 1) * gap
        x0 = r.centerx - total_w // 2
        y0 = r.centery - (3 * ch + 2 * gap) // 2 + ui.px(30)
        self.cards = []
        for i in range(len(LEVELS)):
            cx, cy = i % cols, i // cols
            self.cards.append((pygame.Rect(x0 + cx * (cw + gap), y0 + cy * (ch + gap), cw, ch), i))
        self.back.rect = pygame.Rect(ui.px(24), ui.px(24), ui.px(120), ui.px(40))

    def handle(self, ev):
        if self.back.handle(ev, self.app):
            return
        if ev.type == pygame.MOUSEMOTION:
            self.hover = next((i for rect, i in self.cards if rect.collidepoint(ev.pos)), -1)
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
            for rect, i in self.cards:
                if rect.collidepoint(ev.pos):
                    self.app.sounds.play("click")
                    self.app.goto(PlayScene(self.app, i))
                    return
        elif ev.type == pygame.KEYDOWN:
            if ev.key == pygame.K_ESCAPE:
                self.app.goto(TitleScene(self.app))
            elif pygame.K_1 <= ev.key <= pygame.K_9:
                self.app.goto(PlayScene(self.app, ev.key - pygame.K_1))

    def draw(self, surf):
        ui = self.app.ui
        surf.blit(self.app.world._starfield(surf.get_size()), (0, 0))
        r = surf.get_rect()
        top = self.cards[0][0].y if self.cards else r.centery
        ui.blit(surf, "CHOOSE A TARGET", (r.centerx, top - ui.px(70)), "h1", TEXT, True, "center")
        ui.blit(surf, f"{SHOTS_PER_LEVEL} shots per target. Lighter, slower shots score more.",
                (r.centerx, top - ui.px(38)), "body", DIM, anchor="center")
        for rect, i in self.cards:
            lv = LEVELS[i]
            b = BODIES[lv.target]
            hov = i == self.hover
            ui.panel(surf, rect, PANEL, 235, ACCENT if hov else PANEL_EDGE)
            pr = ui.px(14 + 5 * max(0.0, math.log10(b.radius / 1e6)))
            pc = (rect.x + ui.px(44), rect.y + ui.px(46))
            if lv.target == SATURN:
                pygame.draw.circle(surf, (196, 180, 140), pc, int(pr * 1.8), max(1, int(pr * 0.25)))
            pygame.draw.circle(surf, b.color, pc, pr)
            ui.blit(surf, f"{i + 1}  {b.name.upper()}", (rect.x + ui.px(84), rect.y + ui.px(20)),
                    "h2", TEXT, True)
            for k, line in enumerate(ui.wrap(lv.blurb, "small", rect.w - ui.px(100))[:4]):
                ui.blit(surf, line, (rect.x + ui.px(84), rect.y + ui.px(48) + k * ui.px(17)), "small", DIM)
            best = self.app.save.best.get(b.name, 0)
            draw_stars(surf, ui, (rect.x + ui.px(52), rect.bottom - ui.px(24)), stars_for(lv, best), 8)
            ui.blit(surf, f"best {best:,}" if best else "not broken yet",
                    (rect.right - ui.px(16), rect.bottom - ui.px(24)), "small",
                    GOLD if best else FAINT, anchor="midright")
        self.back.draw(surf, ui)


class PlayScene(Scene):
    """One level: choose a launch site, aim by hand, fire, learn from the miss."""

    def __init__(self, app, level_index: int):
        super().__init__(app)
        self.level_index = level_index
        self.level = LEVELS[level_index]
        self.T = self.level.target
        self.eph = Ephemeris()
        self.U0 = binding_energy(self.eph.mass[self.T], self.eph.radius[self.T])
        self.cam = Camera(app.screen.get_rect())
        self.t_min = EPOCH_T                  # earliest launch date (now)
        self.t_launch = EPOCH_T
        self.angle = 0.0                      # radians from the site's prograde
        self.speed = self.level.speed
        self.mass = 1e20
        self.speed_unit = pick_unit(self.speed, SPEED_REFS).key
        self.mass_unit = pick_unit(self.mass, MASS_REFS).key
        self.site: Optional[np.ndarray] = None   # None = Earth; else a station position
        self.placing = False
        self.shots_left = SHOTS_PER_LEVEL
        self.shots_fired = 0
        self.energy_spent = 0.0               # launch energy of every shot fired so far
        self.state = "aim"                    # aim | flight | outcome | knockout | result
        self.pred: Optional[Prediction] = None          # the full (hidden) flight
        self.preview_shown: Optional[PreviewTrack] = None   # tracking line on screen
        self.preview_job: Optional[PreviewTrack] = None     # tracking line being computed
        self.dirty_at = 0.0
        self.fire_pending = False
        self.history: List[dict] = []
        self.wait_time = 0.0
        self.keyrep = KeyRepeat()
        self.drag_start = None
        self.dragging = False
        self.banner: Optional[Banner] = None
        self.effects: List[Tuple[Explosion, Callable[[], np.ndarray]]] = []
        self.debris: List[Debris] = []
        self.runaways: List[Runaway] = []
        self.knock: Optional[dict] = None
        self.pull_mask: Optional[np.ndarray] = None
        self.pull_dom = -1
        self.rewind: Optional[dict] = None
        self.flash = 0.0
        self.result = None
        self.result_rate = 1.5 * DAY
        self.paused = False
        self.toast = ("", 0.0)
        self.world_t = self.t_launch
        self.overlay_buttons: List[Button] = []
        self.focus: Optional[TextField] = None
        self.outcome_win = False
        self._make_widgets()
        self.layout()
        self.view_overview(snap=True)
        self._invalidate()

    # ----------------------------------------------------------- widgets

    def _make_widgets(self):
        app = self.app
        self.speed_slider = Slider(*SPEED_RANGE, self.speed, self._set_speed)
        self.mass_slider = Slider(*MASS_RANGE, self.mass, self._set_mass)
        self.dial = Dial(self._set_world_angle)
        self.f_speed = TextField(lambda: fmt_speed(self.speed, 5, self.speed_unit), self._type_speed)
        self.f_mass = TextField(lambda: fmt_mass(self.mass, 5, self.mass_unit), self._type_mass)
        self.f_angle = TextField(lambda: f"{math.degrees(self.angle):+.4f} deg", self._type_angle)
        self.f_date = TextField(lambda: fmt_date(self.t_launch), self._type_date)
        self.fields = [self.f_speed, self.f_mass, self.f_angle, self.f_date]
        self.btn_date = [Button("-30d", lambda: self._shift_date(-30 * DAY), size="small"),
                         Button("-1d", lambda: self._shift_date(-DAY), size="small"),
                         Button("+1d", lambda: self._shift_date(DAY), size="small"),
                         Button("+30d", lambda: self._shift_date(30 * DAY), size="small")]
        self.btn_wait = Button("WAIT", lambda: None, size="small", hint="hold W", hold=True)
        self.btn_earth = Button("EARTH", self.use_earth, "normal", hint="E", size="small")
        self.btn_station = Button("STATION", self.start_placing, "normal", hint="P", size="small")
        self.btn_fire = Button("FIRE", self.fire, "fire", hint="Space", size="h2")
        self.btn_menu = Button("MENU", self.open_pause, "ghost", hint="Esc", size="small")
        self.btn_help = Button("HELP", app.show_help, "ghost", hint="H", size="small")
        self.widgets = ([self.speed_slider, self.mass_slider, self.dial, self.btn_wait,
                         self.btn_earth, self.btn_station, self.btn_fire] + self.btn_date)

    def layout(self):
        ui = self.app.ui
        r = self.app.screen.get_rect()
        self.top_h = ui.px(50)
        pw = min(ui.px(380), r.w // 3)
        self.panel = pygame.Rect(r.w - pw - ui.px(10), self.top_h + ui.px(8), pw,
                                 r.h - self.top_h - ui.px(18))
        self.cam.rect = pygame.Rect(0, self.top_h, self.panel.x - ui.px(6), r.h - self.top_h)
        self.btn_menu.rect = pygame.Rect(ui.px(10), ui.px(9), ui.px(98), ui.px(32))
        self.btn_help.rect = pygame.Rect(ui.px(114), ui.px(9), ui.px(90), ui.px(32))
        p = self.panel.inflate(-ui.px(32), 0)
        x, w = p.x, p.w
        fw = int(w * 0.5)                       # width of the typed-value boxes
        fh = ui.px(26)
        # Natural heights; on short windows the gaps shrink, then the dial.
        avail = self.panel.h - ui.px(20)
        fixed = ui.px(70 + 56 + 16 + 62 + 62 + 34 + 58 + 18 + 70 + 52)
        n_gaps = 8
        dial, gap = ui.px(96), ui.px(12)
        need = fixed + dial + n_gaps * gap
        if need > avail:
            gap = max(ui.px(3), (avail - fixed - dial) // n_gaps)
            need = fixed + dial + n_gaps * gap
        if need > avail:
            dial = max(ui.px(60), dial - (need - avail))
        y = self.panel.y + ui.px(12)
        self.y_target = y
        y += ui.px(70) + gap
        self.y_site = y
        half = (w - ui.px(8)) // 2
        self.btn_earth.rect = pygame.Rect(x, y + ui.px(18), half, ui.px(28))
        self.btn_station.rect = pygame.Rect(x + half + ui.px(8), y + ui.px(18), half, ui.px(28))
        self.y_site_status = y + ui.px(50)
        y += ui.px(56) + gap
        self.y_shot = y
        y += ui.px(16) + gap // 2
        self.y_speed = y
        self.f_speed.rect = pygame.Rect(p.right - fw, y - ui.px(3), fw, fh)
        self.speed_slider.rect = pygame.Rect(x, y + ui.px(30), w, ui.px(12))
        y += ui.px(62) + gap
        self.y_mass = y
        self.f_mass.rect = pygame.Rect(p.right - fw, y - ui.px(3), fw, fh)
        self.mass_slider.rect = pygame.Rect(x, y + ui.px(30), w, ui.px(12))
        y += ui.px(62) + gap
        self.y_dir = y
        self.dial.rect = pygame.Rect(x + ui.px(14), y + ui.px(34), dial, dial)
        self.f_angle.rect = pygame.Rect(p.right - fw, y - ui.px(3), fw, fh)
        y += ui.px(34) + dial + gap
        self.y_date = y
        self.f_date.rect = pygame.Rect(p.right - fw, y - ui.px(3), fw, fh)
        bw = (w - ui.px(4) * 5) // 6
        yy = y + ui.px(30)
        for k, b in enumerate(self.btn_date):
            b.rect = pygame.Rect(x + k * (bw + ui.px(4)), yy, bw, ui.px(28))
        self.btn_wait.rect = pygame.Rect(x + 4 * (bw + ui.px(4)), yy, bw * 2 + ui.px(4), ui.px(28))
        y += ui.px(58) + gap
        self.y_last = y
        self.btn_fire.rect = pygame.Rect(x, self.panel.bottom - ui.px(58), w, ui.px(48))
        self._layout_overlay()

    # ----------------------------------------------------------- parameters

    def _params(self) -> ShotParams:
        site = None if self.site is None else (float(self.site[0]), float(self.site[1]))
        return ShotParams(self.t_launch, self.angle, self.speed, self.mass, site)

    def _invalidate(self):
        """The shot changed: the full flight must be recomputed.  The tracking
        line on screen stays until its replacement is ready."""
        self.pred = None
        self.dirty_at = time.monotonic()

    def _set_speed(self, v):
        v = float(min(max(v, SPEED_RANGE[0]), SPEED_RANGE[1]))
        if v != self.speed:
            self.speed = v
            self.speed_slider.value = v
            self.speed_unit = pick_unit(v, SPEED_REFS, self.speed_unit).key
            self._invalidate()

    def _set_mass(self, m):
        m = float(min(max(m, MASS_RANGE[0]), MASS_RANGE[1]))
        if m != self.mass:
            self.mass = m
            self.mass_slider.value = m
            self.mass_unit = pick_unit(m, MASS_REFS, self.mass_unit).key
            self._invalidate()

    def _set_angle(self, a):
        a = (a + math.pi) % (2 * math.pi) - math.pi
        if a != self.angle:
            self.angle = a
            self._invalidate()

    def _set_world_angle(self, world):
        self._set_angle(world - prograde_angle(self.eph, self.t_launch, self.site))

    def _set_date(self, t):
        t = min(max(t, self.t_min), self.t_min + MAX_WAIT)
        if t != self.t_launch:
            self.t_launch = t
            self._invalidate()

    def _shift_date(self, dt):
        self._set_date(self.t_launch + dt)

    # Typed values -------------------------------------------------------

    def _type_speed(self, text: str) -> Optional[str]:
        v, unit = parse_ref(text, SPEED_REFS, self.speed_unit, SI_SPEED)
        if v is None:
            return "Speed: e.g. 2 (in the unit shown), 1.5 x ISS, 0.8 x earth, 3 bullets"
        if not SPEED_RANGE[0] <= v <= SPEED_RANGE[1]:
            return (f"Speed must be between {fmt_speed(SPEED_RANGE[0])} "
                    f"and {fmt_speed(SPEED_RANGE[1])}")
        self.speed_unit = unit
        self._set_speed(v)
        return None

    def _type_mass(self, text: str) -> Optional[str]:
        m, unit = parse_ref(text, MASS_REFS, self.mass_unit, SI_MASS)
        if m is None:
            return "Mass: e.g. 2 (in the unit shown), 0.5 moons, 3 mars, 0.01 jupiter, 40 oceans"
        if not MASS_RANGE[0] <= m <= MASS_RANGE[1]:
            return f"Mass must be between {fmt_mass(MASS_RANGE[0])} and {fmt_mass(MASS_RANGE[1])}"
        self.mass_unit = unit
        self._set_mass(m)
        return None

    def _type_angle(self, text: str) -> Optional[str]:
        v = parse_quantity(text, {"": 1.0, "deg": 1.0, "d": 1.0, "o": 1.0}, "deg")
        if v is None:
            return "Direction: degrees from prograde, e.g. -37.125"
        self._set_angle(math.radians(v))
        return None

    def _type_date(self, text: str) -> Optional[str]:
        text = text.strip()
        try:
            if "-" in text[1:]:
                t = date_to_t(datetime.strptime(text, "%Y-%m-%d"))
            else:
                t = self.t_min + float(text.lstrip("+").rstrip("dD ").strip()) * DAY
        except (ValueError, OverflowError):
            return "Date: YYYY-MM-DD, or +days after the earliest date"
        if t < self.t_min - 1:
            return f"Earliest launch is {fmt_date(self.t_min)}"
        self._set_date(t)
        return None

    # Launch site ----------------------------------------------------------

    def use_earth(self):
        if self.state == "aim":
            self.placing = False
            if self.site is not None:
                self.site = None
                self._invalidate()

    def start_placing(self):
        if self.state == "aim":
            self.placing = not self.placing
            if self.placing:
                self._toast("Click the map to place the launch station (outside the red zone).", 4)
                if self.eph.alive[self.T] and self.T != MOON:
                    P = self.eph.positions(self.t_launch)
                    zone = no_launch_radius(self.eph.radius[self.T], self.T)
                    self.cam.frame([P[self.T] - 2.2 * zone, P[self.T] + 2.2 * zone])

    def station_problem(self, pos, t=None) -> Optional[str]:
        """Why a station can't be at pos at time t (None if it can)."""
        t = self.t_launch if t is None else t
        P = self.eph.positions(t)
        if float(np.hypot(*pos)) < 0.05 * AU:
            return "Too close to the Sun."
        if self.eph.alive[self.T]:
            zone = no_launch_radius(self.eph.radius[self.T], self.T)
            if float(np.hypot(*(pos - P[self.T]))) < zone:
                return f"Inside {BODIES[self.T].name}'s no-launch zone ({fmt_dist(zone)})."
        for b in range(1, N_BODIES):
            if self.eph.alive[b] and float(np.hypot(*(pos - P[b]))) < 2 * hitbox_radius(self.eph.radius[b], b, b == self.T):
                return f"Too close to {BODIES[b].name}."
        return None

    def place_station(self, pos):
        why = self.station_problem(pos)
        if why:
            self._toast(why + " Pick another spot.", 3)
            self.app.sounds.play("fail")
            return
        self.site = np.asarray(pos, dtype=float)
        self.placing = False
        self._invalidate()
        self.app.sounds.play("click")

    def escape_speed(self) -> float:
        rs = slug_radius(self.mass)
        return math.sqrt(2 * G * (self.eph.mass[EARTH] + self.mass) /
                         (self.eph.radius[EARTH] + LAUNCH_ALTITUDE + rs))

    def site_pos(self, t=None) -> np.ndarray:
        if self.site is not None:
            return self.site
        return self.eph.positions(self.t_launch if t is None else t)[EARTH]

    # ----------------------------------------------------------- actions

    def fire(self):
        if self.state != "aim":
            return
        if self.focus is not None:
            self._commit_focus()
        if self.site is not None:
            why = self.station_problem(self.site)
            if why:
                self._toast(f"Can't fire from here: {why}", 4)
                return
        if self.pred is None or not self.pred.done:
            self.fire_pending = True
            if self.pred is None:
                self.pred = Prediction(self.eph, self.T, self._params(), self.level.horizon)
            return
        self._start_flight()

    def view_overview(self, snap=False):
        P = self.eph.positions(self.t_launch)
        pts = [P[SUN], self.site_pos()]
        if self.eph.alive[self.T]:
            pts.append(P[self.T])
            if self.T != MOON:
                # Also where the target is heading over the next while.
                ahead = min(self.level.horizon, 0.25 * 2 * math.pi * math.sqrt(
                    ORBIT_SIZE[self.T] ** 3 / (G * BODIES[SUN].mass)))
                pts += list(self.eph.positions(self.t_launch + np.linspace(0, ahead, 12))[:, self.T])
            # ...and where your last shot passed it, so the miss marker is in view.
            if self.history:
                pred = self.history[-1]["pred"]
                if pred.kind != "hit" and math.isfinite(pred.t_closest):
                    pts += [pred.closest_pos, self.eph.positions(pred.t_closest)[self.T]]
        if self.T == MOON and self.site is None:
            self.cam.frame([P[EARTH] - 4.3e8, P[EARTH] + 4.3e8], snap=snap)
        else:
            self.cam.frame(pts, margin=0.1, snap=snap)

    def view_body(self, b, half):
        P = self.eph.positions(self.world_t)
        self.cam.frame([P[b]], min_half=half)

    # ----------------------------------------------------------- flight

    def _pulled_bodies(self, pred: Prediction) -> np.ndarray:
        """Bodies the shot really moves (the ones _resolve will apply its
        gravity to): a 0/1 mask over bodies."""
        t_end = pred.t_out
        _, V = self.eph.state(t_end)
        kick = pred.kick_at(t_end)
        mask = np.zeros(N_BODIES)
        for i in range(1, N_BODIES):
            if i == EARTH or not self.eph.alive[i]:
                continue
            parent = BODIES[i].parent
            if (i == pred.hit_body or float(np.hypot(*kick[i]))
                    >= 0.01 * float(np.hypot(*(V[i] - V[parent])))):
                mask[i] = 1.0
        return mask

    def flight_offsets(self) -> Optional[np.ndarray]:
        """During the flight: how far each body has been pulled so far."""
        if self.state != "flight" or self.pull_mask is None or not self.pull_mask.any():
            return None
        return self.flight_pred.displacement(self.flight_t) * self.pull_mask[:, None]

    def shot_shift(self, t: float) -> np.ndarray:
        """The shot is integrated relative to the body it is dealing with;
        when that body is being pulled, the shot moves with it."""
        if self.pull_dom < 0:
            return np.zeros(2)
        return self.flight_pred.displacement(t)[self.pull_dom]

    def _start_flight(self):
        pred = self.pred
        self.eph_before = self.eph.copy()
        self.pull_mask = self._pulled_bodies(pred)
        mags = np.hypot(*pred.displacement(pred.t_out).T) * self.pull_mask
        self.pull_dom = int(np.argmax(mags)) if mags.max() > 0 else -1
        self.fire_pending = False
        self.placing = False
        self.shots_left -= 1
        self.shots_fired += 1
        self.energy_spent += 0.5 * pred.params.mass * max(pred.params.speed, SCORE_MIN_SPEED) ** 2
        self.flight_pred = pred
        eph, T = self.eph, self.T
        ts, rs, vs = pred.path()
        t0, t_end = float(ts[0]), max(float(pred.t_play_end), float(ts[0]) + 60.0)
        self.flight_t0, self.flight_t1 = t0, t_end
        # Playback at an even pace, so you can follow it; only the final
        # approach (the last few hitbox-widths) is slowed down and zoomed.
        body = pred.hit_body if pred.hit_body >= 0 and pred.hit_body not in (SUN, EARTH) else T
        H = hitbox_radius(eph.radius[body], body, body == T) if eph.alive[body] else AU
        if pred.kind in ("hit", "other"):
            t_enc = pred.t_hit
        elif math.isfinite(pred.t_closest) and pred.closest < 6 * H:
            t_enc = pred.t_closest
        else:
            t_enc = None
        self.flight_focus = body if t_enc is not None and eph.alive[body] else -1
        segs = [(t0, t_end, 5.5)]
        if t_enc is not None:
            sel = ts <= t_enc
            t_app = t0
            if sel.sum() > 1 and eph.alive[body]:
                d = np.hypot(*(rs[sel] - eph.positions(ts[sel])[:, body]).T)
                far = np.flatnonzero(d > 5 * H)
                if far.size:
                    t_app = float(ts[sel][far[-1]])
            if t_app - t0 > 0.05 * (t_end - t0):
                segs = [(t0, t_app, 4.5), (t_app, t_end, 2.6)]
        self.segments = [(a, b, d) for a, b, d in segs if b - a > 1.0] or [(t0, t_end, 4.0)]
        self.play_seg = 0
        self.play_age = 0.0
        self.flight_t = t0
        self.state = "flight"
        # One steady camera for the cruise: launch site, the whole shot path
        # and the target's path over the same time.
        tt = np.linspace(t0, t_end, 60)
        shown = rs[ts <= t_end + 1.0]                    # only the part you will watch
        pts = [shown[:: max(1, len(shown) // 120)], [self.site_pos(t0)]]
        if eph.alive[T]:
            pts.append(eph.positions(tt)[:, T])
        self.cam.frame(np.vstack(pts), margin=0.08)
        self.app.sounds.play("launch")
        self.cam.shake = self.app.ui.px(3)

    def _flight_update(self, dt):
        keys = pygame.key.get_pressed()
        mult = 4.0 if (keys[pygame.K_SPACE] or keys[pygame.K_RSHIFT] or keys[pygame.K_LSHIFT]) else 1.0
        self.play_age += dt * mult
        while self.play_seg < len(self.segments):
            a, b, d = self.segments[self.play_seg]
            if self.play_age < d:
                self.flight_t = a + (b - a) * (self.play_age / d)
                break
            self.play_age -= d
            self.play_seg += 1
        else:
            self.flight_t = self.segments[-1][1]
            self._resolve()
            return
        self.world_t = self.flight_t
        if self.play_seg == len(self.segments) - 1 and len(self.segments) > 1 and self.flight_focus >= 0:
            # The encounter: zoom in on the target and the shot.
            pred = self.flight_pred
            p = pred.position(self.flight_t) + self.shot_shift(self.flight_t)
            P = self.eph.positions(self.flight_t)
            off = self.flight_offsets()
            if off is not None:
                P = P + off
            f = self.flight_focus
            self.cam.frame([P[f], p], margin=0.15, min_half=1.6 * hitbox_radius(self.eph.radius[f], f, f == self.T))

    def skip_flight(self):
        if self.state == "flight":
            self.flight_t = self.segments[-1][1]
            self.play_seg = len(self.segments)
            self.world_t = self.flight_t
            self._resolve()
        elif self.state == "knockout":
            self.knock["age"] = self.knock["dur"]

    # ----------------------------------------------------------- outcome

    def _resolve(self):
        """Apply the shot's consequences.

        1. What it struck.  A DEAD-ON hit (the real planet) shatters it if the
           impact energy beats its remaining integrity, otherwise the planet
           swallows the shot (its momentum and mass) and takes damage.  A
           GRAZE (inside the hitbox, but swinging past) gives the planet the
           flyby's gravitational kick; if that does not knock it out of
           orbit, it takes partial damage instead.
        2. The shot's gravity tugged on everything else it passed.
        3. A target that is shattered, knocked out of orbit or flung away
           means you win.
        """
        pred, eph, T = self.flight_pred, self.eph, self.T
        self.state = "outcome"
        self.outcome_age = 0.0
        hit = pred.kind in ("hit", "other")
        t_out = pred.t_hit if hit else pred.t_play_end
        self.world_t = t_out
        P, V = eph.state(t_out)
        if self.pull_mask is not None:                 # where the shot's gravity dragged them
            P = P + pred.displacement(t_out) * self.pull_mask[:, None]
        m = pred.params.mass
        kick = pred.kick_at(t_out).copy()              # what it had given them by then
        events: Dict[int, str] = {}
        b = pred.hit_body
        summary: List[Tuple[str, tuple]] = []
        title, title_color = "MISSED", WARN

        # 1. What it struck.
        if hit and b == SUN:
            summary.append(("Plunged into the Sun.", WARN))
            title = "BURNED UP"
            self.app.sounds.play("thud")
        elif hit and b == EARTH:
            summary.append(("Fell back to Earth: launch faster than the escape speed.", WARN))
            title = "FELL BACK"
            self.app.sounds.play("thud")
        elif hit:
            M, R = eph.mass[b], eph.radius[b]
            U = binding_energy(M, R)
            name = BODIES[b].name
            kick[b] = 0.0
            if pred.zone == "direct":
                # It really struck the planet: shatter it, or it swallows the shot.
                v_shot = V[b] + pred.v_imp_vec
                v_cm = (M * V[b] + m * v_shot) / (M + m)
                if pred.energy >= eph.hp[b] * U:
                    self._destroy(b, t_out, P[b], v_cm, pred.energy - eph.hp[b] * U, M + m)
                    events[b] = "destroyed"
                else:
                    eph.add_mass(b, m, slug_radius(m))
                    status = self._move_body(b, t_out, P, V, v_cm)
                    if status:
                        events[b] = status
                    else:
                        dmg = pred.energy / U
                        eph.hp[b] = max(0.01, eph.hp[b] - dmg)
                        events[b] = "damaged"
                        self._hit_effect(b, big=True)
                        summary.append((f"DIRECT HIT on {name} at {fmt_speed(pred.v_imp)}: {self._pct(dmg)} "
                                        f"damage. Integrity now {self._pct(eph.hp[b])}.", WARN))
                        summary.append(("Not enough energy to shatter it: go heavier or faster.", DIM))
                        title = "DIRECT HIT"
            else:
                # Inside the hitbox.  First the flyby's gravity: does it throw the
                # planet out of orbit?  If not, the hit does damage.
                status = self._move_body(b, t_out, P, V, V[b] + pred.flyby_kick)
                if status:
                    events[b] = status
                else:
                    bull = pred.zone == "bullseye"
                    dmg = min(pred.energy / U, 1.0) * pred.graze_factor if not bull else pred.energy / U
                    if dmg >= eph.hp[b] - 1e-9:
                        self._destroy(b, t_out, P[b], V[b], max(0.0, pred.energy - eph.hp[b] * U), M)
                        events[b] = "destroyed"
                    else:
                        eph.hp[b] -= dmg
                        events[b] = "damaged"
                        self._hit_effect(b, big=bull)
                        H = hitbox_radius(R, b, b == T)
                        frac = pred.q / H
                        where = ("in the bullseye" if bull else "at the very edge" if frac > 0.93
                                 else f"{frac:.0%} of the way out from the centre")
                        summary.append((f"HIT {name} {where}: {self._pct(dmg)} damage. "
                                        f"Integrity now {self._pct(eph.hp[b])}.", WARN))
                        summary.append(("Not enough energy: go heavier or faster." if bull else
                                        "Closer to the centre does more damage; the bullseye does full damage.",
                                        DIM))
                        title = "BULLSEYE" if bull else "HIT"

        # 2. The shot's gravity tugged on everything it passed.  Tugs under 1%
        #    of a body's orbital speed are left out (they cannot knock anything
        #    out of orbit, and this way a clean miss leaves the solar system as
        #    it was).
        changed = bool(events)
        for i in range(1, N_BODIES):
            if i == EARTH or i in events or not eph.alive[i]:
                continue
            parent = BODIES[i].parent
            if float(np.hypot(*kick[i])) < 0.01 * float(np.hypot(*(V[i] - V[parent]))):
                continue
            changed = True
            status = self._move_body(i, t_out, P, V, V[i] + kick[i])
            if status:
                events[i] = status

        # 3. What it means.
        win_kind = events.get(T) if events.get(T) in ("destroyed", "knocked", "unbound") else None
        if not win_kind:
            if events.get(T) == "damaged":
                title_color = WARN
            elif not hit and pred.kind == "escaped":
                summary += self._miss_lines(pred)
                summary.append(("Then it left the solar system.", DIM))
            elif not hit or b != T:
                if hit and b not in (SUN, EARTH):
                    summary.insert(0, (f"Your shot hit {BODIES[b].name} on the way.", WARN))
                    title = "WRONG PLANET"
                summary += self._miss_lines(pred)
        if not hit and math.isfinite(pred.t_closest) and eph.alive[T]:
            self.cam.frame([pred.closest_pos, eph.positions(pred.t_closest)[T]], margin=0.25,
                           min_half=2 * hitbox_radius(eph.radius[T], T))
        collateral = [i for i, k in events.items() if i != T and k in ("destroyed", "knocked", "unbound")]
        for i in collateral:
            verb = {"destroyed": "destroyed", "knocked": "knocked out of orbit", "unbound": "flung away"}[events[i]]
            summary.append((f"Collateral: {BODIES[i].name} {verb}!", BAD))
        self.history.append({"n": self.shots_fired, "pred": pred, "lines": summary, "win": bool(win_kind),
                             "t_end": t_out})
        self.outcome_win = bool(win_kind)
        self.world_changed = changed
        self.last_launch = pred.params.t0
        if win_kind:
            self._win(pred, win_kind)
            return
        if collateral and title == "MISSED":
            title, title_color = "WRONG TARGET", BAD
        sub = ""
        if events.get(T) == "damaged":
            sub = f"{BODIES[T].name} integrity {self._pct(eph.hp[T])}"
        elif summary and len(summary[0][0]) < 70:
            sub = summary[0][0]
        self.banner = Banner(title, sub, title_color)
        if not (hit and b not in (SUN, EARTH)):
            self.app.sounds.play("fail")

    def _move_body(self, b: int, t: float, P, V, v_new) -> Optional[str]:
        """Give body b velocity v_new at time t.  Returns "knocked" or
        "unbound" if that throws it out of its orbit (None if the orbit
        merely shifts).  A target knocked out gets the knock-out cinematic."""
        eph = self.eph
        parent = BODIES[b].parent
        r_rel, v_rel = P[b] - P[parent], v_new - V[parent]
        status, a_old, a_new, e_new = eph.orbit_change(b, t, r_rel, v_rel)
        old_rel = eph.orbit_polyline(b, t, 360) if status != "kept" else None
        if status == "unbound" or not eph.set_orbit_from_state(b, t, r_rel, v_rel):
            run = Runaway(eph, b, t, P[b], v_new)
            eph.destroy(b)
            self.runaways.append(run)
            ex = Explosion(self.app.ui, BODIES[b].color, big=False, seed=b + 3)
            self.effects.append((ex, lambda rr=run: rr.r.copy()))
            if b == self.T:
                self._start_knockout(b, "unbound", t, old_rel, a_old, a_new, e_new, run, r_rel, v_rel)
            return "unbound"
        if status == "knocked":
            if b == self.T:
                self._start_knockout(b, "knocked", t, old_rel, a_old, a_new, e_new, None, r_rel, v_rel)
            else:
                ex = Explosion(self.app.ui, BODIES[b].color, big=False, seed=b + 5)
                self.effects.append((ex, lambda bb=b: self.eph.positions(self.world_t)[bb]))
            return "knocked"
        return None

    def _miss_lines(self, pred: Prediction) -> List[Tuple[str, tuple]]:
        """Where the shot went relative to the target: the information you
        need to correct the next one."""
        eph, T = self.eph, self.T
        if not eph.alive[T] or not math.isfinite(pred.t_closest):
            return [("Never came near the target.", DIM)]
        P, V = eph.state(pred.t_closest)
        parent = BODIES[T].parent
        d = pred.closest_pos - P[T]
        dist = float(np.hypot(*d))
        hb = hitbox_radius(eph.radius[T], T)
        rp = P[T] - P[parent]
        vp = V[T] - V[parent]
        radial = float(d @ rp) / float(np.hypot(*rp))
        along = float(d @ vp) / float(np.hypot(*vp))
        if pred.t_closest - pred.params.t0 < 0.01 * max(pred.t_play_end - pred.params.t0, 1.0):
            return [(f"Went the wrong way: it was never closer to {BODIES[T].name} than at launch "
                     f"({fmt_dist(dist)}).", TEXT)]
        lines = [(f"Missed {BODIES[T].name} by {fmt_dist(dist)} ({dist / hb:,.1f} hitboxes),", TEXT),
                 (f"{fmt_dist(abs(radial))} {'outside' if radial > 0 else 'inside'} its orbit, "
                  f"{fmt_dist(abs(along))} {'ahead of' if along > 0 else 'behind'} it,", DIM),
                 (f"{fmt_span(pred.t_closest - pred.params.t0)} after launch.", DIM)]
        if abs(along) >= abs(radial):
            hint = ("You were late (it had already passed): aim further along its arrows, or launch faster."
                    if along < 0 else
                    "You were early (it hadn't arrived yet): aim less far ahead, or launch slower.")
        else:
            hint = ("You passed outside its orbit: aim more toward the Sun." if radial > 0 else
                    "You passed inside its orbit: aim more away from the Sun, or launch faster.")
        lines.append((hint, ACCENT))
        return lines

    def _destroy(self, b, t, pos, v_cm, excess, mass):
        eph = self.eph
        R = eph.radius[b]
        eph.hp[b] = 0.0
        v_spread = math.sqrt(2 * G * mass / R * 0.7 + max(0.0, excess) / mass)
        deb = Debris(eph, b, t, pos, v_cm, v_spread, seed=b + 17 * self.shots_fired)
        self.debris.append(deb)
        self.effects.append((Explosion(self.app.ui, BODIES[b].color, True, seed=b),
                             lambda d=deb: d.r.mean(axis=0)))
        self.flash = 1.0
        self.cam.shake = self.app.ui.px(16)
        self.app.sounds.play("boom")
        eph.destroy(b)

    def _win(self, pred, kind):
        score = level_score(self.U0, self.energy_spent)
        lv = self.level
        new_best = self.app.save.record(lv, score)
        name = BODIES[self.T].name.upper()
        hit = pred.kind == "hit"
        self.result = {"win": True, "score": score, "stars": stars_for(lv, score), "new_best": new_best,
                       "mass": pred.params.mass, "speed": pred.params.speed,
                       "v_imp": pred.v_imp if hit else 0.0, "direct": hit and pred.direct,
                       "flight": (pred.t_hit if hit else pred.t_play_end) - pred.params.t0,
                       "shot": self.shots_fired, "kind": kind, "energy": self.energy_spent,
                       "site": "Earth" if pred.params.site is None else "a station"}
        if kind == "destroyed":
            sub = "It shattered." if self.shots_fired == 1 else "The final blow."
            self.banner = Banner(f"{name} DESTROYED!", f"+{score:,} points", GOLD, 3.2)
            self.result["how"] = sub
        else:
            k = self.knock
            self.state = "knockout"
            self.result.update(a_old=k["a_old"], a_new=k["a_new"], e_new=k["e_new"])
            parent = BODIES[k["parent"]].name
            if kind == "unbound":
                title = f"{name} FLUNG OUT OF ORBIT!"
                sub = f"It is escaping {'the Sun' if k['parent'] == SUN else parent} forever"
            else:
                title = f"{name} KNOCKED OUT OF ORBIT!"
                change = k["a_new"] / k["a_old"] - 1
                sub = (f"Orbit {fmt_dist(k['a_old'])} -> {fmt_dist(k['a_new'])} across "
                       f"({change:+.0%})" if abs(change) > 0.2 else
                       f"Orbit stretched into a long ellipse (eccentricity {k['e_new']:.2f})")
            self.result["how"] = sub
            self.banner = Banner(title, sub, GOLD, k["dur"])
            self._frame_knockout(snap=False)
        self.app.sounds.play("win")

    def _outcome_update(self, dt):
        self.outcome_age += dt
        rate = 2 * DAY if self.T != MOON else 0.25 * DAY
        self.world_t += rate * dt * min(1.0, self.outcome_age / 1.5)
        if self.outcome_age > 3.4:
            if self.outcome_win:
                self.state = "result"
                self._layout_overlay()
            elif self.shots_left <= 0:
                self.result = {"win": False}
                self.state = "result"
                self.app.sounds.play("fail")
                self._layout_overlay()
            else:
                # Every shot is fired from the same moment: the solar system goes
                # back to how it was at launch (damage stays), shown as a quick
                # rewind - so what you learned from this shot applies directly.
                self._restore_world()
                self.state = "rewind"
                self.rewind = {"from": self.world_t, "to": self.last_launch, "age": 0.0, "dur": 1.4}
                self.banner = Banner("REWINDING", "Back to your launch moment - damage stays", DIM, 1.6)
                self.view_overview()

    def _restore_world(self):
        """Undo the orbit changes of the last shot (its damage, and anything it
        destroyed, stay)."""
        snap = getattr(self, "eph_before", None)
        if snap is None:
            return
        eph = self.eph
        for name in ("a0", "adot", "e0", "edot", "L0", "Ldot", "w0", "wdot", "t0", "dir", "mass", "radius"):
            getattr(eph, name)[:] = getattr(snap, name)
        eph.version += 1
        self.debris = []          # wreckage of a collateral victim would rewind into a planet
        self.runaways = []

    def _back_to_aim(self):
        self.state = "aim"
        self.world_t = self.t_launch
        self.preview_shown = None
        self.preview_job = None
        self._invalidate()
        self.view_overview()

    def _rewind_update(self, dt):
        rw = self.rewind
        rw["age"] = min(rw["dur"], rw["age"] + dt)
        s = rw["age"] / rw["dur"]
        s = s * s * (3 - 2 * s)                      # ease in and out
        self.world_t = rw["from"] + (rw["to"] - rw["from"]) * s
        if rw["age"] >= rw["dur"]:
            self.t_launch = rw["to"]
            self.rewind = None
            self._back_to_aim()

    # ----------------------------------------------------------- overlays

    def open_pause(self):
        if self.state == "result":
            return
        if self.focus is not None:
            self.focus.cancel()
            self.focus = None
            return
        if self.placing:
            self.placing = False
            return
        self.paused = not self.paused
        self._layout_overlay()

    def _layout_overlay(self):
        app, ui = self.app, self.app.ui
        r = app.screen.get_rect()
        btns = []
        if self.paused:
            btns = [Button("RESUME", self.open_pause, "primary", hint="Esc"),
                    Button("RESTART LEVEL", lambda: app.goto(PlayScene(app, self.level_index))),
                    Button("CHOOSE TARGET", lambda: app.goto(LevelSelectScene(app))),
                    Button("SOUND: " + ("ON" if app.sounds.enabled else "OFF"), self._toggle_sound),
                    Button("QUIT TO TITLE", lambda: app.goto(TitleScene(app)), "ghost")]
            w, h = ui.px(320), ui.px(48)
            y = r.centery - (len(btns) * (h + ui.px(10))) // 2 + ui.px(20)
            for b in btns:
                b.rect = pygame.Rect(r.centerx - w // 2, y, w, h)
                y += h + ui.px(10)
        elif self.state == "result" and self.result is not None:
            nxt = self.level_index + 1
            btns = [Button("RETRY", lambda: app.goto(PlayScene(app, self.level_index)), hint="R")]
            if self.result["win"] and nxt < len(LEVELS):
                btns.append(Button("NEXT TARGET", lambda: app.goto(PlayScene(app, nxt)), "primary", hint="Enter"))
            btns.append(Button("TARGETS", lambda: app.goto(LevelSelectScene(app)), "ghost", hint="Esc"))
            w, h = ui.px(170), ui.px(46)
            total = len(btns) * w + (len(btns) - 1) * ui.px(12)
            x = r.centerx - total // 2
            y = r.centery + ui.px(170)
            for b in btns:
                b.rect = pygame.Rect(x, y, w, h)
                x += w + ui.px(12)
        self.overlay_buttons = btns

    def _toggle_sound(self):
        s = self.app.sounds
        s.enabled = not s.enabled
        self.app.save.sound = s.enabled
        self.app.save.save()
        self._layout_overlay()

    def _toast(self, text, secs=3.0):
        self.toast = (text, time.monotonic() + secs)

    # ----------------------------------------------------------- input

    def _commit_focus(self):
        f = self.focus
        self.focus = None
        if f is not None:
            err = f.finish()
            if err:
                self._toast(err, 4)
                self.app.sounds.play("fail")

    def handle(self, ev):
        app = self.app
        if self.overlay_buttons:
            for b in self.overlay_buttons:
                if b.handle(ev, app):
                    return
            if ev.type == pygame.KEYDOWN:
                if self.paused and ev.key == pygame.K_ESCAPE:
                    self.open_pause()
                elif self.state == "result":
                    if ev.key == pygame.K_r:
                        app.goto(PlayScene(app, self.level_index))
                    elif ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and self.result["win"] \
                            and self.level_index + 1 < len(LEVELS):
                        app.goto(PlayScene(app, self.level_index + 1))
                    elif ev.key == pygame.K_ESCAPE:
                        app.goto(LevelSelectScene(app))
            return
        # A typed-value box being edited gets every key.
        if self.focus is not None and ev.type == pygame.KEYDOWN:
            res = self.focus.key(ev)
            if res == "done":
                self._commit_focus()
            elif res == "cancel":
                self.focus.cancel()
                self.focus = None
            elif res == "next":
                i = self.fields.index(self.focus)
                self._commit_focus()
                if self.state == "aim":
                    self.focus = self.fields[(i + 1) % len(self.fields)]
                    self.focus.begin()
            return
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            clicked = next((f for f in self.fields if f.rect.collidepoint(ev.pos)), None) \
                if self.state == "aim" else None
            if self.focus is not None and clicked is not self.focus:
                self._commit_focus()
            if clicked is not None:
                if clicked is not self.focus:
                    self.focus = clicked
                    clicked.begin()
                    app.sounds.play("click")
                return
        for w in (self.btn_menu, self.btn_help):
            if w.handle(ev, app):
                return
        if ev.type == pygame.KEYDOWN:
            self._key(ev)
            return
        if self.state == "aim":
            for w in self.widgets:
                if w.handle(ev, app):
                    return
        self._map_mouse(ev)

    def _key(self, ev):
        k = ev.key
        mods = pygame.key.get_mods()
        if k == pygame.K_ESCAPE:
            self.open_pause()
        elif k in (pygame.K_h, pygame.K_F1):
            self.app.show_help()
        elif k == pygame.K_1:
            self.view_overview()
        elif k == pygame.K_2:
            if self.site is None:
                self.view_body(EARTH, 60 * self.eph.radius[EARTH])
            else:
                self.cam.frame([self.site], min_half=5e9)
        elif k == pygame.K_3 and self.eph.alive[self.T]:
            self.view_body(self.T, 3 * hitbox_radius(self.eph.radius[self.T], self.T))
        elif self.state in ("flight", "knockout"):
            if k in (pygame.K_s, pygame.K_RETURN, pygame.K_KP_ENTER):
                self.skip_flight()
        elif self.state == "aim":
            if k in (pygame.K_SPACE, pygame.K_RETURN, pygame.K_KP_ENTER):
                self.fire()
            elif k == pygame.K_p:
                self.start_placing()
            elif k == pygame.K_e:
                self.use_earth()
            elif k == pygame.K_TAB:
                self.focus = self.f_speed
                self.f_speed.begin()
            elif k == pygame.K_LEFTBRACKET:
                self._shift_date(-(30 if mods & pygame.KMOD_SHIFT else 1) * DAY)
            elif k == pygame.K_RIGHTBRACKET:
                self._shift_date((30 if mods & pygame.KMOD_SHIFT else 1) * DAY)

    def _map_mouse(self, ev):
        cam = self.cam
        if ev.type == pygame.MOUSEWHEEL:
            mx, my = pygame.mouse.get_pos()
            if cam.rect.collidepoint((mx, my)):
                cam.zoom_at(1.18 ** ev.y, mx, my)
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button in (1, 2, 3) and cam.rect.collidepoint(ev.pos):
            self.drag_start = ev.pos
            self.dragging = ev.button != 1
        elif ev.type == pygame.MOUSEMOTION and self.drag_start is not None:
            if not self.dragging:
                dx, dy = ev.pos[0] - self.drag_start[0], ev.pos[1] - self.drag_start[1]
                self.dragging = dx * dx + dy * dy > 25
            if self.dragging:
                cam.pan(*ev.rel)
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button in (1, 2, 3) and self.drag_start is not None:
            if not self.dragging and ev.button == 1 and self.state == "aim":
                w = cam.to_world(*ev.pos)
                if self.placing:
                    self.place_station(w)
                else:
                    sp = self.site_pos()
                    self._set_world_angle(math.atan2(w[1] - sp[1], w[0] - sp[0]))
            self.drag_start = None
            self.dragging = False

    # ----------------------------------------------------------- update

    def update(self, dt):
        if self.state != "knockout":
            encounter = (self.state == "flight" and len(getattr(self, "segments", [])) > 1
                         and self.play_seg == len(self.segments) - 1)
            self.cam.update(dt, 9.0 if encounter else 4.0 if self.state == "flight" else 6.0)
        else:
            # Pull back quickly to show the whole scene, then follow gently.
            self.cam.update(dt, 7.0 if self.knock["age"] < 1.2 else 3.5)
        for ex, _ in self.effects:
            ex.update(dt)
        self.effects = [(e, a) for e, a in self.effects if not e.done]
        self.flash = max(0.0, self.flash - dt * 2.2)
        if self.banner is not None:
            self.banner.age += dt
            if self.banner.done:
                self.banner = None
        if self.paused:
            return
        if self.state == "aim":
            self._aim_update(dt)
        elif self.state == "flight":
            self._flight_update(dt)
        elif self.state == "outcome":
            self._outcome_update(dt)
        elif self.state == "knockout":
            self._knockout_update(dt)
        elif self.state == "rewind":
            self._rewind_update(dt)
        elif self.state == "result":
            if self.knock is not None:
                self.world_t += self.result_rate * dt
                pos, pp = self._knock_positions()
                self.knock["trail"].append(pos - pp)
                if len(self.knock["trail"]) > 900:
                    self.knock["trail"] = self.knock["trail"][::2]
            else:
                self.world_t += 1.5 * DAY * dt if self.T != MOON else 0.2 * DAY * dt
        for d in self.debris:
            d.advance_to(self.world_t)
        for r in self.runaways:
            r.advance_to(self.world_t)

    def _aim_update(self, dt):
        if self.focus is None:               # no shortcuts while typing
            keys = pygame.key.get_pressed()
            mods = pygame.key.get_mods()
            shift, ctrl = mods & pygame.KMOD_SHIFT, mods & pygame.KMOD_CTRL
            watched = (pygame.K_LEFT, pygame.K_RIGHT, pygame.K_UP, pygame.K_DOWN,
                       pygame.K_PAGEUP, pygame.K_PAGEDOWN)
            for k in self.keyrep.update(dt, keys, watched):
                if k in (pygame.K_LEFT, pygame.K_RIGHT):
                    step = math.radians(0.001 if (shift and ctrl) else 0.01 if ctrl else 0.1 if shift else 1.0)
                    self._set_angle(self.angle + (step if k == pygame.K_LEFT else -step))
                elif k in (pygame.K_UP, pygame.K_DOWN):
                    f = 1.001 if shift else 1.1 if ctrl else 1.01
                    self._set_speed(self.speed * (f if k == pygame.K_UP else 1 / f))
                elif k in (pygame.K_PAGEUP, pygame.K_PAGEDOWN):
                    f = 1.05 if shift else 2.0
                    self._set_mass(self.mass * (f if k == pygame.K_PAGEUP else 1 / f))
            waiting = keys[pygame.K_w] or self.btn_wait.pressed
        else:
            waiting = self.btn_wait.pressed
        if waiting:
            self.wait_time += dt
            rate = min(400.0, 6.0 * 2 ** (self.wait_time / 0.5)) * DAY
            self._set_date(self.t_launch + rate * dt)
        else:
            self.wait_time = 0.0
        self.world_t = self.t_launch
        self._compute_step()

    # ----------------------------------------------------------- drawing

    def draw(self, surf):
        ui = self.app.ui
        eph = self.eph
        scr = self.app.world.draw(surf, self.cam, eph, self.world_t, target=self.T,
                                  offsets=self.flight_offsets())
        clip = surf.get_clip()
        surf.set_clip(self.cam.rect)
        self._draw_zones(surf)
        for d in self.debris:
            pts = self.cam.to_screen(d.r)
            col = lerp_color(BG, d.color, 0.9)
            w, h = surf.get_size()
            for (x, y), s in zip(pts, d.size):
                if -5 < x < w + 5 and -5 < y < h + 5:
                    pygame.draw.circle(surf, col, (int(x), int(y)), max(1, int(s * ui.scale)))
        if self.knock is not None:
            self._draw_knock(surf)
        self._draw_runaways(surf)
        if self.state == "aim":
            self._draw_history(surf)
            self._draw_aim_layer(surf, scr)
        elif self.state in ("flight", "outcome"):
            self._draw_flight_layer(surf)
        for ex, anchor in self.effects:
            ex.draw(surf, self.cam.to_screen(anchor()))
        if self.banner is not None:
            self.banner.draw(surf, ui, (self.cam.rect.centerx, self.cam.rect.y + ui.px(90)))
        self._draw_map_hud(surf)
        surf.set_clip(clip)
        if self.flash > 0.02:
            ui.veil(surf, (255, 240, 220, 200 * self.flash ** 2))
        self._draw_topbar(surf)
        if self.state == "aim":
            self._draw_panel(surf)
        else:
            self._draw_flight_panel(surf)
        if self.state == "result" and self.result is not None:
            self._draw_result(surf)
        if self.paused:
            self._draw_pause(surf)
        text, until = self.toast
        if text and time.monotonic() < until:
            img = ui.text(text, "body", TEXT)
            r = img.get_rect(midbottom=(self.cam.rect.centerx, self.cam.rect.bottom - ui.px(48)))
            ui.panel(surf, r.inflate(ui.px(24), ui.px(12)), (20, 24, 44), 235)
            surf.blit(img, r)

    def _circle(self, surf, center_world, radius_m, color, width=1):
        c = self.cam.to_screen(center_world)
        r = radius_m * self.cam.scale
        w, h = surf.get_size()
        if 3 <= r < 6 * max(w, h) and abs(c[0] - w / 2) < w + r and abs(c[1] - h / 2) < h + r:
            pygame.draw.circle(surf, color, (int(c[0]), int(c[1])), int(r), width)

    def _draw_zones(self, surf):
        """The target's hitbox (with its bullseye) and integrity, and (with a
        station) the no-launch zone."""
        eph, T, ui = self.eph, self.T, self.app.ui
        if eph.alive[T] and self.state != "knockout":
            P = eph.positions(self.world_t)
            off = self.flight_offsets()
            if off is not None:
                P = P + off
            R = eph.radius[T]
            H = hitbox_radius(R, T)
            self._circle(surf, P[T], H, lerp_color(BG, BAD, 0.8), 2)
            self._circle(surf, P[T], BULLSEYE * H, lerp_color(BG, BAD, 0.55), 1)
            c = self.cam.to_screen(P[T])
            rr = H * self.cam.scale
            if 30 < rr < 3000 and self.state == "aim":
                ui.blit(surf, "HITBOX", (c[0], c[1] - rr - ui.px(4)), "tiny", lerp_color(BG, BAD, 0.8), True,
                        "midbottom")
            if self.state == "aim" and (self.placing or self.site is not None):
                self._circle(surf, P[T], no_launch_radius(R, T), lerp_color(BG, BAD, 0.45))
            if eph.hp[T] < 0.999:
                rr2 = max(body_px(ui, T, R, self.cam.scale), min(rr, ui.px(60)))
                if rr2 < 2000:
                    bw, bh = ui.px(64), ui.px(6)
                    bar = pygame.Rect(int(c[0] - bw / 2), int(c[1] - rr2 - ui.px(16)), bw, bh)
                    pygame.draw.rect(surf, (40, 30, 40), bar, border_radius=ui.px(3))
                    fill = bar.copy()
                    fill.w = max(1, int(bw * eph.hp[T]))
                    pygame.draw.rect(surf, lerp_color(BAD, GOOD, eph.hp[T]), fill, border_radius=ui.px(3))
        if self.site is not None and self.state not in ("result", "knockout"):
            s = self.cam.to_screen(self.site)
            x, y, k = int(s[0]), int(s[1]), ui.px(6)
            ok = self.station_problem(self.site, self.t_launch if self.state == "aim" else None) is None
            col = ACCENT if ok else BAD
            pygame.draw.polygon(surf, col, [(x, y - k), (x + k, y), (x, y + k), (x - k, y)], 2)
            ui.blit(surf, "STATION", (x + k + ui.px(4), y - ui.px(8)), "tiny", col, True)

    def _draw_path(self, surf, pred: Prediction, upto: Optional[float] = None, dim: float = 0.0,
                   fade_from: Optional[float] = None, color_a=TRAJ_A, color_b=TRAJ_B, width: int = 2,
                   shift_body: int = -1):
        ts, rs, vs = pred.path()
        if len(ts) < 2:
            return
        if shift_body >= 0 and len(pred.flight.path_dr) == len(ts):
            # The path as seen with the pulled body: shift by its displacement.
            rs = rs + np.array(pred.flight.path_dr)[:, shift_body]
        if upto is not None:
            k = int(np.searchsorted(ts, upto))
            ts, rs = ts[:k], rs[:k]
            if len(ts) < 1:
                return
            ts = np.append(ts, upto)
            end = pred.position(upto)
            if shift_body >= 0:
                end = end + pred.displacement(upto)[shift_body]
            rs = np.vstack([rs, end])
        pts = self.cam.to_screen(rs)
        n = len(pts)
        chunk = max(2, n // 32)
        span = max(ts[-1] - ts[0], 1.0)
        for i in range(0, n - 1, chunk - 1):
            seg = pts[i:i + chunk]
            f = (ts[min(i, n - 1)] - ts[0]) / span
            col = lerp_color(color_a, color_b, f)
            a = 1.0 - dim
            if fade_from is not None and ts[min(i, n - 1)] > fade_from:
                a *= max(0.0, 1.0 - (ts[min(i, n - 1)] - fade_from) / max(ts[-1] - fade_from, 1.0))
            draw_polyline(surf, seg, lerp_color(BG, col, a), width if a > 0.6 else 1)

    def _draw_aim_layer(self, surf, scr):
        ui, eph = self.app.ui, self.eph
        # How long the shot will likely take, judged from the tracking line.
        span = 60 * DAY
        pv = self.preview_shown
        if pv is not None and len(pv.path()[0]) > 1:
            ts = pv.path()[0]
            span = max(span, (ts[-1] - ts[0]) / PREVIEW_FRACTION * 1.5)
        span = min(span, self.level.horizon)
        step = self._tick_step(span)
        self.aim_tick_step = step
        # Where the target is going (arrows), with the same time marks as your shot.
        if eph.alive[self.T]:
            self._draw_track(surf, self.T, self.t_launch, self.t_launch + span, self.t_launch, step,
                             lerp_color(BG, BODIES[self.T].color, 0.95))
        self._draw_preview(surf)
        # Aim arrow from the launch site.
        e = self.cam.to_screen(self.site_pos())
        a = self.angle + prograde_angle(eph, self.t_launch, self.site)
        L = ui.px(46)
        tip = (e[0] + L * math.cos(a), e[1] - L * math.sin(a))
        pygame.draw.line(surf, ACCENT, (int(e[0]), int(e[1])), (int(tip[0]), int(tip[1])), ui.px(2))
        for da in (2.6, -2.6):
            q = (tip[0] + ui.px(9) * math.cos(a + da), tip[1] - ui.px(9) * math.sin(a + da))
            pygame.draw.line(surf, ACCENT, (int(tip[0]), int(tip[1])), (int(q[0]), int(q[1])), ui.px(2))
        if self.placing:
            mx, my = pygame.mouse.get_pos()
            if self.cam.rect.collidepoint((mx, my)):
                w = self.cam.to_world(mx, my)
                why = self.station_problem(w)
                col = BAD if why else ACCENT
                k = ui.px(7)
                pygame.draw.polygon(surf, col, [(mx, my - k), (mx + k, my), (mx, my + k), (mx - k, my)], 1)
                ui.blit(surf, why or f"{fmt_dist(float(np.hypot(*w)))} from the Sun",
                        (mx + ui.px(12), my + ui.px(8)), "small", col)

    def _draw_history(self, surf):
        """Earlier shots, drawn in full.  Every shot starts from the same
        moment, so they line up: for a miss, a dashed link shows where the
        target was when your shot passed closest."""
        ui, eph = self.app.ui, self.eph
        for h in self.history:
            pred = h["pred"]
            self._draw_path(surf, pred, upto=h["t_end"], dim=0.55, color_a=(150, 160, 190),
                            color_b=(200, 150, 190), width=1)
            col = (210, 200, 230)
            p = self.cam.to_screen(pred.position(h["t_end"]))
            if pred.kind != "hit" and math.isfinite(pred.t_closest) and eph.alive[self.T]:
                p = self.cam.to_screen(pred.closest_pos)
                g = self.cam.to_screen(eph.positions(pred.t_closest)[self.T])
                pts = np.linspace(p, g, 24)
                for i in range(0, 23, 2):
                    draw_polyline(surf, pts[i:i + 2], lerp_color(BG, col, 0.7), 1)
                R = eph.radius[self.T]
                gr = int(max(body_px(ui, self.T, R, self.cam.scale), ui.px(5)))
                pygame.draw.circle(surf, lerp_color(BG, BODIES[self.T].color, 0.8), (int(g[0]), int(g[1])), gr, 1)
                ui.blit(surf, f"{BODIES[self.T].name} then", (g[0] + gr + ui.px(4), g[1] - ui.px(6)), "tiny",
                        lerp_color(BG, BODIES[self.T].color, 0.8))
            pygame.draw.circle(surf, col, (int(p[0]), int(p[1])), ui.px(3))
            ui.blit(surf, str(h["n"]), (p[0] + ui.px(5), p[1] - ui.px(16)), "small", col, True)

    def _draw_flight_layer(self, surf):
        ui, eph = self.app.ui, self.eph
        pred = self.flight_pred
        t = self.flight_t if self.state == "flight" else min(self.world_t, pred.t_play_end)
        tt = min(t, pred.t_play_end)
        # The target: where it has been (solid) and where it is going (arrows).
        if eph.alive[self.T] and self.state == "flight":
            col = lerp_color(BG, BODIES[self.T].color, 0.9)
            step = self._tick_step(self.flight_t1 - self.flight_t0)
            self._draw_track(surf, self.T, self.flight_t0, tt, self.flight_t0, step,
                             lerp_color(BG, col, 0.5), arrows=False, labels=False, solid=True)
            self._draw_track(surf, self.T, tt, self.flight_t1, self.flight_t0, step, col)
        self._draw_path(surf, pred, upto=tt, shift_body=self.pull_dom)
        if self.state == "flight" or pred.kind not in ("hit", "other"):
            p = self.cam.to_screen(pred.position(tt) + self.shot_shift(tt))
            x, y = int(p[0]), int(p[1])
            pygame.draw.circle(surf, (255, 255, 255), (x, y), ui.px(5))
            pygame.draw.circle(surf, TRAJ_B, (x, y), ui.px(10), 2)
            if self.state == "flight":
                ui.blit(surf, "YOUR SHOT", (x + ui.px(12), y - ui.px(8)), "tiny", (255, 255, 255), True)
        if self.state == "outcome" and pred.kind != "hit" and math.isfinite(pred.t_closest) and eph.alive[self.T]:
            # Where the target was when the shot passed closest.
            p = self.cam.to_screen(pred.closest_pos)
            g = self.cam.to_screen(eph.positions(pred.t_closest)[self.T])
            pts = np.linspace(p, g, 30)
            for i in range(0, 29, 2):
                draw_polyline(surf, pts[i:i + 2], (230, 220, 240), 1)
            ui.blit(surf, f"missed by {fmt_dist(pred.closest)}", ((p[0] + g[0]) / 2 + ui.px(8),
                    (p[1] + g[1]) / 2), "small", (230, 220, 240), True)
            col = lerp_color(BG, BODIES[self.T].color, 0.9)
            gr = int(max(body_px(ui, self.T, eph.radius[self.T], self.cam.scale), ui.px(6)))
            pygame.draw.circle(surf, col, (int(g[0]), int(g[1])), gr, 2)
            ui.blit(surf, f"{BODIES[self.T].name} was here", (g[0] + gr + ui.px(5), g[1] - ui.px(7)), "small",
                    col, True)

    def _draw_topbar(self, surf):
        ui = self.app.ui
        r = surf.get_rect()
        bar = pygame.Rect(0, 0, r.w, self.top_h)
        pygame.draw.rect(surf, (10, 13, 26), bar)
        pygame.draw.line(surf, PANEL_EDGE, (0, bar.bottom - 1), (r.w, bar.bottom - 1))
        self.btn_menu.draw(surf, ui)
        self.btn_help.draw(surf, ui)
        name = BODIES[self.T].name.upper()
        ui.blit(surf, f"TARGET {self.level_index + 1}:  {name}", (ui.px(222), bar.centery), "h2", TEXT, True,
                "midleft")
        days = (self.world_t - EPOCH_T) / DAY
        ui.blit(surf, fmt_date(self.world_t), (bar.centerx, bar.centery - ui.px(8)), "h2", TEXT, True, "center")
        ui.blit(surf, f"day {days:,.0f} of the mission", (bar.centerx, bar.centery + ui.px(12)), "tiny", DIM,
                anchor="center")
        x = r.w - ui.px(16)
        best = self.app.save.best.get(BODIES[self.T].name, 0)
        img = ui.text(f"best {best:,}" if best else "no best yet", "small", GOLD if best else FAINT)
        surf.blit(img, img.get_rect(midright=(x, bar.centery)))
        x -= img.get_width() + ui.px(26)
        for k in range(SHOTS_PER_LEVEL):
            filled = k < self.shots_left
            c = (x - k * ui.px(16), bar.centery)
            pygame.draw.circle(surf, ACCENT if filled else (50, 58, 90), c, ui.px(5), 0 if filled else 1)
        ui.blit(surf, "SHOTS", (x - SHOTS_PER_LEVEL * ui.px(16) - ui.px(4), bar.centery), "small", DIM,
                anchor="midright")

    def _section(self, surf, y, title, right_text: str = ""):
        ui = self.app.ui
        x = self.panel.x + ui.px(16)
        right = self.panel.right - ui.px(16)
        img = ui.text(title, "tiny", FAINT, True)
        surf.blit(img, (x, y))
        x_end = right
        if right_text:
            room = right - (x + img.get_width() + ui.px(24))
            rr = ui.blit_fit(surf, right_text, (right, y), room, "tiny", DIM, anchor="topright")
            x_end = rr.x - ui.px(8)
        if x_end > x + img.get_width() + ui.px(8):
            pygame.draw.line(surf, (40, 48, 80), (x + img.get_width() + ui.px(8), y + img.get_height() // 2),
                             (x_end, y + img.get_height() // 2))

    def _draw_panel(self, surf):
        ui, eph, T = self.app.ui, self.eph, self.T
        ui.panel(surf, self.panel)
        x = self.panel.x + ui.px(16)
        right = self.panel.right - ui.px(16)
        # ---- target
        self._section(surf, self.y_target, "TARGET")
        b = BODIES[T]
        y = self.y_target + ui.px(16)
        pygame.draw.circle(surf, b.color, (x + ui.px(9), y + ui.px(11)), ui.px(8))
        ui.blit(surf, b.name, (x + ui.px(26), y + ui.px(1)), "h2", TEXT, True)
        if eph.alive[T]:
            M, R = eph.mass[T], eph.radius[T]
            P = eph.positions(self.t_launch)
            ui.blit(surf, f"{fmt_dist(float(np.hypot(*(P[T] - self.site_pos()))))} from you",
                    (right, y + ui.px(4)), "small", DIM, anchor="topright")
            hp = eph.hp[T]
            ui.blit(surf, "Integrity", (x, y + ui.px(26)), "small", DIM)
            bar = pygame.Rect(x + ui.px(70), y + ui.px(30), right - x - ui.px(118), ui.px(8))
            pygame.draw.rect(surf, (36, 44, 74), bar, border_radius=ui.px(4))
            fill = bar.copy()
            fill.w = max(1, int(bar.w * hp))
            pygame.draw.rect(surf, lerp_color(BAD, GOOD, hp), fill, border_radius=ui.px(4))
            ui.blit(surf, self._pct(hp), (right, y + ui.px(26)), "small", TEXT, True, "topright")
            ui.blit_fit(surf, f"Shatters with {fmt_energy(hp * binding_energy(M, R))}",
                        (x, y + ui.px(44)), right - x, "tiny", GOLD)
        # ---- launch site
        self._section(surf, self.y_site, "LAUNCH SITE")
        self.btn_earth.style = "primary" if self.site is None and not self.placing else "normal"
        self.btn_station.style = "primary" if (self.site is not None or self.placing) else "normal"
        self.btn_earth.draw(surf, ui)
        self.btn_station.draw(surf, ui)
        if self.placing:
            status, col = "Click the map to place the station.", ACCENT
        elif self.site is None:
            vesc = self.escape_speed()
            status = f"From Earth: needs {fmt_speed(vesc, 3, self.speed_unit)} to escape"
            col = BAD if self.speed < vesc else DIM
        else:
            why = self.station_problem(self.site)
            status = why or (f"Station {fmt_dist(float(np.hypot(*self.site)))} from the Sun, "
                             f"orbiting at {fmt_speed(float(np.hypot(*station_velocity(self.site))))}")
            col = BAD if why else DIM
        ui.blit_fit(surf, status, (x, self.y_site_status), right - x, "tiny", col)
        # ---- shot
        e_launch = 0.5 * self.mass * max(self.speed, SCORE_MIN_SPEED) ** 2
        self._section(surf, self.y_shot, "YOUR SHOT", "energy: " + fmt_energy(e_launch))
        su = next(u for u in SPEED_REFS if u.key == self.speed_unit)
        mu_ = next(u for u in MASS_REFS if u.key == self.mass_unit)
        ui.blit(surf, "Launch speed", (x, self.y_speed), "body", TEXT)
        self.f_speed.draw(surf, ui)
        self.speed_slider.draw(surf, ui)
        ui.blit(surf, "vs Earth" if self.site is None else "vs station", (x, self.y_speed + ui.px(18)),
                "tiny", FAINT)
        ui.blit_fit(surf, f"{su.one} = {su.what}", (x, self.speed_slider.rect.bottom + ui.px(4)), right - x,
                    "tiny", FAINT)
        ui.blit(surf, "Mass", (x, self.y_mass), "body", TEXT)
        self.f_mass.draw(surf, ui)
        self.mass_slider.draw(surf, ui)
        ui.blit_fit(surf, f"1 {mu_.one} = {mu_.what};  a ball {2 * slug_radius(self.mass) / 1e3:,.0f} km across",
                    (x, self.mass_slider.rect.bottom + ui.px(4)), right - x, "tiny", FAINT)
        ui.blit(surf, "Direction", (x, self.y_dir), "body", TEXT)
        self.f_angle.draw(surf, ui)
        pro = prograde_angle(eph, self.t_launch, self.site)
        sp = self.site_pos()
        sun_a = math.atan2(-sp[1], -sp[0])
        self.dial.draw(surf, ui, self.angle + pro, pro, sun_a)
        tx = self.dial.rect.right + ui.px(44)
        ty = self.dial.rect.centery - ui.px(22)
        ui.blit(surf, "degrees from prograde", (tx, ty), "tiny", DIM)
        ui.blit(surf, "drag the dial, click the map,", (tx, ty + ui.px(16)), "tiny", FAINT)
        ui.blit(surf, "Left/Right (+Shift, +Ctrl),", (tx, ty + ui.px(30)), "tiny", FAINT)
        ui.blit(surf, "or type an exact value", (tx, ty + ui.px(44)), "tiny", FAINT)
        ui.blit(surf, "Launch date", (x, self.y_date), "body", TEXT)
        self.f_date.draw(surf, ui)
        waited = (self.t_launch - self.t_min) / DAY
        ui.blit(surf, f"+{waited:,.0f} days" if waited >= 0.5 else "earliest",
                (x, self.y_date + ui.px(16)), "tiny", FAINT)
        for btn in self.btn_date + [self.btn_wait]:
            btn.draw(surf, ui)
        # ---- last shot
        self._section(surf, self.y_last, "LAST SHOT")
        y = self.y_last + ui.px(18)
        if self.history:
            h = self.history[-1]
            for text, color in h["lines"][:4]:
                for line in ui.wrap(text, "small", right - x)[:3]:
                    if y > self.btn_fire.rect.y - ui.px(18):
                        break
                    ui.blit(surf, line, (x, y), "small", color)
                    y += ui.px(16)
        else:
            for line in ui.wrap("The tracking line shows only the first part of the flight. "
                                "Fire, then use the miss report to correct.", "small", right - x):
                ui.blit(surf, line, (x, y), "small", DIM)
                y += ui.px(16)
        # ---- fire
        ok_site = self.site is None or self.station_problem(self.site) is None
        self.btn_fire.enabled = self.state == "aim" and eph.alive[T] and ok_site and not self.placing
        self.btn_fire.label = "LAUNCHING..." if self.fire_pending else "FIRE"
        self.btn_fire.draw(surf, ui)

    def _draw_flight_panel(self, surf):
        ui = self.app.ui
        pred = self.flight_pred
        ui.panel(surf, self.panel)
        x = self.panel.x + ui.px(16)
        right = self.panel.right - ui.px(16)
        y = self.panel.y + ui.px(16)
        self._section(surf, y, f"SHOT {self.shots_fired}")
        y += ui.px(24)
        if self.state == "flight":
            tt = min(self.flight_t, pred.t_play_end)
        else:
            tt = pred.t_hit if pred.kind in ("hit", "other") else pred.t_play_end
        rows = [("Flight time", fmt_span(tt - pred.params.t0)),
                ("Mass", fmt_mass(pred.params.mass)),
                ("Launch speed", fmt_speed(pred.params.speed))]
        p = pred.position(tt)
        ts, rs, vs = pred.path()
        i = min(len(ts) - 1, max(0, int(np.searchsorted(ts, tt))))
        v = vs[i]
        P, V = self.eph.state(tt)
        rows.append(("Speed vs Sun", fmt_speed(float(np.hypot(*v)))))
        rows.append(("Distance from Sun", fmt_dist(float(np.hypot(*p)))))
        if self.eph.alive[self.T]:
            rows.append((f"To {BODIES[self.T].name}", fmt_dist(float(np.hypot(*(p - P[self.T]))))))
            rows.append((f"Speed vs {BODIES[self.T].name}", fmt_speed(float(np.hypot(*(v - V[self.T]))))))
            rows.append((f"{BODIES[self.T].name} integrity", self._pct(self.eph.hp[self.T])))
        for label, val in rows:
            ui.blit(surf, label, (x, y), "body", DIM)
            ui.blit(surf, val, (right, y), "body", TEXT, True, "topright")
            y += ui.px(24)
        y += ui.px(10)
        if self.state == "flight":
            ui.blit(surf, "hold Space to speed up,  S to skip", (x, y), "small", FAINT)
        elif self.state == "knockout":
            ui.blit(surf, "S to skip", (x, y), "small", FAINT)
        elif self.history:
            for text, color in self.history[-1]["lines"][:5]:
                for line in ui.wrap(text, "small", right - x)[:3]:
                    ui.blit(surf, line, (x, y), "small", color)
                    y += ui.px(17)

    def _draw_map_hud(self, surf):
        ui = self.app.ui
        r = self.cam.rect
        if self.state == "aim":
            hint = ("wheel zoom  -  drag pan  -  click: aim" + ("" if not self.placing else " / place station") +
                    "  -  P station, E Earth  -  1 / 2 / 3 views  -  Space fire")
            ui.blit(surf, hint, (r.x + ui.px(14), r.bottom - ui.px(14)), "tiny", FAINT, anchor="bottomleft")
        target_px = ui.px(120)
        m = target_px / self.cam.scale
        unit, um = ("AU", AU) if m >= 0.02 * AU else ("km", 1000.0)
        val = m / um
        base = 10 ** math.floor(math.log10(val))
        nice = next(k * base for k in (5, 2, 1) if k * base <= val)
        px = nice * um * self.cam.scale
        x2, y = r.right - ui.px(18), r.bottom - ui.px(18)
        pygame.draw.line(surf, DIM, (x2 - px, y), (x2, y), 1)
        pygame.draw.line(surf, DIM, (x2 - px, y - ui.px(4)), (x2 - px, y + ui.px(4)), 1)
        pygame.draw.line(surf, DIM, (x2, y - ui.px(4)), (x2, y + ui.px(4)), 1)
        label = f"{nice:,.0f} {unit}" if nice >= 1 else f"{nice:g} {unit}"
        ui.blit(surf, label, (x2 - px / 2, y - ui.px(6)), "tiny", DIM, anchor="midbottom")

    def _draw_result(self, surf):
        ui = self.app.ui
        r = surf.get_rect()
        ui.veil(surf, (4, 6, 14, 120 if self.knock is not None else 150))
        box = pygame.Rect(0, 0, ui.px(600), ui.px(440))
        box.center = (r.centerx, r.centery + ui.px(20))
        res = self.result
        ui.panel(surf, box, PANEL, 240, GOLD if res["win"] else PANEL_EDGE)
        name = BODIES[self.T].name.upper()
        y = box.y + ui.px(24)
        if res["win"]:
            title = {"destroyed": f"{name} DESTROYED", "knocked": f"{name} KNOCKED OUT OF ORBIT",
                     "unbound": f"{name} FLUNG OUT OF ORBIT"}[res["kind"]]
            ui.blit(surf, title, (box.centerx, y), "h1", GOLD, True, "midtop")
            y += ui.px(36)
            ui.blit(surf, res.get("how", ""), (box.centerx, y), "small", DIM, anchor="midtop")
            y += ui.px(26)
            draw_stars(surf, ui, (box.centerx, y + ui.px(14)), res["stars"], 15)
            y += ui.px(40)
            ui.blit(surf, f"{res['score']:,} points", (box.centerx, y), "big", TEXT, True, "midtop")
            y += ui.px(52)
            if res["new_best"]:
                ui.blit(surf, "NEW BEST", (box.centerx, y - ui.px(8)), "small", GOOD, True, "midtop")
                y += ui.px(14)
            rows = [("Shots used", f"{res['shot']} of {SHOTS_PER_LEVEL}"),
                    (f"Winning shot, from {res['site']}", f"{fmt_mass(res['mass'])} at {fmt_speed(res['speed'])}"),
                    ("Energy you spent (all shots)", fmt_energy(res["energy"])),
                    (f"{BODIES[self.T].name} could take", fmt_energy(self.U0)),
                    ("Flight", fmt_span(res["flight"]))]
            if res["kind"] == "destroyed" and res["v_imp"] > 0:
                rows.append(("Final blow", ("dead-on" if res["direct"] else "graze") +
                             f" at {fmt_speed(res['v_imp'])}"))
            for a, b in rows:
                ui.blit(surf, a, (box.x + ui.px(32), y), "small", DIM)
                ui.blit(surf, b, (box.right - ui.px(32), y), "small", TEXT, anchor="topright")
                y += ui.px(19)
            lv = self.level
            nxt = lv.stars[0] if res["stars"] < 2 else lv.stars[1] if res["stars"] < 3 else None
            if nxt:
                ui.blit(surf, f"{nxt:,} points for the next star: spend less energy (lighter, slower shots).",
                        (box.centerx, y + ui.px(6)), "tiny", FAINT, anchor="midtop")
        else:
            ui.blit(surf, "OUT OF SHOTS", (box.centerx, y), "h1", BAD, True, "midtop")
            y += ui.px(60)
            hp = self.eph.hp[self.T] if self.eph.alive[self.T] else 0.0
            for line in ui.wrap(f"{BODIES[self.T].name} survives with {self._pct(hp)} integrity. Study where "
                                "your shots went - they are still drawn on the map - and try again.",
                                "body", box.w - ui.px(80)):
                ui.blit(surf, line, (box.centerx, y), "body", DIM, anchor="midtop")
                y += ui.px(22)
        for b in self.overlay_buttons:
            b.draw(surf, ui)

    def _draw_pause(self, surf):
        ui = self.app.ui
        r = surf.get_rect()
        ui.veil(surf, (4, 6, 14, 170))
        ui.blit(surf, "PAUSED", (r.centerx, self.overlay_buttons[0].rect.y - ui.px(50)), "h1", TEXT, True,
                "center")
        for b in self.overlay_buttons:
            b.draw(surf, ui)

    @staticmethod
    def _pct(x: float) -> str:
        x = max(0.0, x) * 100
        return f"{x:.0f}%" if x >= 1 else f"{x:.2g}%"

    def _hit_effect(self, b: int, big: bool):
        ex = Explosion(self.app.ui, BODIES[b].color, big=False, seed=self.shots_fired + 7 * b)
        self.effects.append((ex, lambda bb=b: self.eph.positions(self.world_t)[bb]))
        self.cam.shake = self.app.ui.px(8 if big else 4)
        self.app.sounds.play("thud")

    def _start_knockout(self, b, kind, t, old_rel, a_old, a_new, e_new, run, r_rel, v_rel):
        """Set up the cinematic: the old orbit stays as a ghost while the
        planet swings out along its new path."""
        parent = BODIES[b].parent
        mu = G * (self.eph.mass[parent] + self.eph.mass[b])
        p_old = 2 * math.pi * math.sqrt(a_old ** 3 / mu)
        if kind == "knocked":
            p_new = 2 * math.pi * math.sqrt(a_new ** 3 / mu)
            span = 0.45 * min(p_old, p_new)
        else:
            span = 3.0 * float(np.hypot(*r_rel)) / max(float(np.hypot(*v_rel)), 1.0)
        span = min(max(span, 3 * DAY), 60 * YEAR)
        self.knock = {"body": b, "kind": kind, "t0": t, "old_rel": old_rel, "parent": parent,
                      "a_old": a_old, "a_new": a_new, "e_new": e_new, "run": run,
                      "span": span, "dur": 7.0, "age": 0.0, "trail": []}

    def _knock_positions(self):
        """(current position, parent position) of the knocked-out body."""
        k, eph = self.knock, self.eph
        P = eph.positions(self.world_t)
        pp = P[k["parent"]] if eph.alive[k["parent"]] else np.zeros(2)
        if k["run"] is not None:
            return k["run"].r.copy(), pp
        return P[k["body"]].copy(), pp

    def _frame_knockout(self, snap=False):
        k, eph = self.knock, self.eph
        pos, pp = self._knock_positions()
        pts = [pos]
        # Lead the camera: also frame where the planet will be a moment from now.
        ahead = k["span"] / k["dur"] * 0.8
        if k["run"] is not None:
            pts.append(pos + k["run"].v * ahead)
        elif eph.alive[k["body"]]:
            pts.append(eph.positions(self.world_t + ahead)[k["body"]])
        if k["old_rel"] is not None:
            pts += list(k["old_rel"][::12] + pp)
        if k["kind"] == "knocked" and eph.alive[k["body"]]:
            new = eph.orbit_polyline(k["body"], self.world_t, 120)
            if new is not None:
                pts += list(new[::4] + pp)
        else:
            pts += [np.asarray(p) + pp for p in k["trail"][::4]]
        self.cam.frame(pts, margin=0.16, snap=snap)

    def _knockout_update(self, dt):
        k = self.knock
        k["age"] = min(k["dur"], k["age"] + dt)
        s = k["age"] / k["dur"]
        self.world_t = k["t0"] + k["span"] * s ** 1.4
        pos, pp = self._knock_positions()
        k["trail"].append(pos - pp)
        if len(k["trail"]) > 900:
            k["trail"] = k["trail"][::2]
        self._frame_knockout()
        if k["age"] >= k["dur"]:
            self.result_rate = 0.3 * k["span"] / k["dur"]
            self.state = "result"
            self._layout_overlay()

    def _compute_step(self):
        """Background work for this frame, most urgent first.

        1. The tracking line.  The one on screen is never removed: a new one
           is computed for the current settings and replaces it when ready
           (meanwhile the old one is turned and moved to follow the aim).
        2. The full flight, once the settings have stopped changing (or at
           once if FIRE was pressed).
        """
        start = time.perf_counter()
        cur = self._params()
        if self.preview_job is None and not self._preview_current(self.preview_shown, cur):
            self.preview_job = PreviewTrack(self.eph, self.T, cur, self.level.horizon, PREVIEW_FRACTION)
        if self.preview_job is not None:
            if self.preview_job.advance(COMPUTE_BUDGET):
                self.preview_shown = self.preview_job
                self.preview_job = None
        if self.pred is None and (self.fire_pending or (
                self._preview_current(self.preview_shown, cur)
                and time.monotonic() - self.dirty_at > 0.25)):
            self.pred = Prediction(self.eph, self.T, cur, self.level.horizon)
        if self.pred is not None and not self.pred.done:
            left = (COMPUTE_BUDGET + 0.004 if self.fire_pending else COMPUTE_BUDGET) - (time.perf_counter() - start)
            self.pred.advance(max(0.002, left))
        if self.fire_pending and self.pred is not None and self.pred.done:
            self._start_flight()

    def _preview_current(self, pv: Optional["PreviewTrack"], cur: ShotParams) -> bool:
        if pv is None or pv.eph_version != self.eph.version:
            return False
        p = pv.params
        return (p.t0 == cur.t0 and p.angle == cur.angle and p.speed == cur.speed and p.mass == cur.mass
                and p.site == cur.site)

    def _draw_knock(self, surf):
        """Ghost of the old orbit, the new orbit, and the planet's trail."""
        ui, eph, k = self.app.ui, self.eph, self.knock
        b = k["body"]
        pos, pp = self._knock_positions()
        col = BODIES[b].color
        if k["old_rel"] is not None:
            pts = self.cam.to_screen(k["old_rel"] + pp)
            ghost = lerp_color(BG, col, 0.55)
            for i in range(0, len(pts) - 1, 4):                     # dashed
                seg = pts[i:i + 3]
                if len(seg) >= 2:
                    draw_polyline(surf, seg, ghost, 1)
            lp = pts[len(pts) // 8]
            ui.blit(surf, "OLD ORBIT", (lp[0] + ui.px(6), lp[1]), "tiny", ghost, True)
        if k["kind"] == "knocked" and eph.alive[b]:
            new = eph.orbit_polyline(b, self.world_t, 360)
            if new is not None:
                pts = self.cam.to_screen(new + pp)
                draw_polyline(surf, pts, lerp_color(BG, GOLD, 0.8), 2)
                lp = pts[int(len(pts) * 0.6)]
                ui.blit(surf, "NEW ORBIT", (lp[0] + ui.px(6), lp[1]), "tiny", GOLD, True)
        if len(k["trail"]) > 1:
            pts = self.cam.to_screen(np.array(k["trail"]) + pp)
            n = len(pts)
            step = max(1, n // 40)
            for i in range(0, n - 1, step):
                f = i / max(1, n - 1)
                draw_polyline(surf, pts[i:i + step + 1], lerp_color(BG, GOLD, 0.25 + 0.75 * f), 2)

    def _draw_runaways(self, surf):
        ui = self.app.ui
        w, h = surf.get_size()
        for run in self.runaways:
            p = self.cam.to_screen(run.r)
            if not (-50 < p[0] < w + 50 and -50 < p[1] < h + 50):
                continue
            r = max(2, int(body_px(ui, run.body, self.eph.radius[run.body], self.cam.scale)))
            pygame.draw.circle(surf, BODIES[run.body].color, (int(p[0]), int(p[1])), r)
            ui.blit(surf, BODIES[run.body].name, (p[0] + r + ui.px(5), p[1] - r - ui.px(13)), "small",
                    GOLD if run.body == self.T else DIM, bold=run.body == self.T)

    def _draw_preview(self, surf):
        """The tracking line.  Always drawn: while a fresh one is being
        computed, the last one is moved to the current launch point and
        turned by the change in aim, so it follows the controls instantly.
        Dots mark the same round times as the target's path ("+30 d")."""
        ui = self.app.ui
        pv = self.preview_shown
        if pv is None:
            return
        ts, rs, vs = pv.path()
        if len(ts) < 2:
            return
        cur = self._params()
        current = self._preview_current(pv, cur)
        if current:
            pts_w = rs
            shift = None
        else:
            origin = launch_states(self.eph, cur.t0, [cur.angle], cur.speed, cur.mass, cur.site)[0][0]
            rot = (self.angle + prograde_angle(self.eph, self.t_launch, self.site)) - pv.world_angle
            rot = (rot + math.pi) % (2 * math.pi) - math.pi
            rel = rs - pv.origin
            c, s = (math.cos(rot), math.sin(rot)) if abs(rot) < math.radians(25) else (1.0, 0.0)
            rel = np.stack([c * rel[:, 0] - s * rel[:, 1], s * rel[:, 0] + c * rel[:, 1]], axis=1)
            pts_w = rel + origin
            shift = (c, s, pv.origin, origin)
        pts = self.cam.to_screen(pts_w)
        n = len(pts)
        fade_from = 0.7
        chunk = max(2, n // 32)
        span = max(ts[-1] - ts[0], 1.0)
        for i in range(0, n - 1, chunk - 1):
            f = (ts[min(i, n - 1)] - ts[0]) / span
            col = lerp_color(TRAJ_A, TRAJ_B, f)
            a = 1.0 if f < fade_from else max(0.0, 1.0 - (f - fade_from) / (1 - fade_from))
            if not current:
                a *= 0.8
            draw_polyline(surf, pts[i:i + chunk], lerp_color(BG, col, a), 2 if a > 0.6 else 1)
        step = getattr(self, "aim_tick_step", 0.0)
        if step > 0:
            for tt in np.arange(ts[0] + step, ts[-1], step)[:12]:
                pw = hermite(ts, rs, vs, tt)
                if shift is not None:
                    c, s, o0, o1 = shift
                    d = pw - o0
                    pw = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]]) + o1
                p = self.cam.to_screen(pw)
                pygame.draw.circle(surf, (235, 240, 255), (int(p[0]), int(p[1])), ui.px(4))
                ui.blit(surf, self._tick_label(tt - ts[0]), (p[0] + ui.px(7), p[1] - ui.px(16)), "tiny",
                        (235, 240, 255))

    @staticmethod
    def _tick_step(span: float) -> float:
        """A round time step giving about 4-6 marks over `span` seconds."""
        for d in (1 / 24, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 50, 100, 200, 365.25, 730.5, 1826.25, 3652.5):
            if span / (d * DAY) <= 6:
                return d * DAY
        return 7305 * DAY

    @staticmethod
    def _tick_label(dt: float) -> str:
        if dt < 2 * DAY:
            return f"+{dt / 3600:.0f} h"
        if dt < 2 * YEAR:
            return f"+{dt / DAY:.0f} d"
        return f"+{dt / YEAR:.1f} y"

    def _draw_track(self, surf, body: int, t_from: float, t_to: float, t0: float, step: float,
                    color, arrows: bool = True, labels: bool = True, solid: bool = False):
        """A body's path between two times: dashed, with arrowheads showing
        which way it moves, and dots at round times after t0 ("+30 d")."""
        ui, eph = self.app.ui, self.eph
        if not eph.alive[body] or t_to <= t_from:
            return
        n = 240
        ts = np.linspace(t_from, t_to, n)
        pts = self.cam.to_screen(eph.positions(ts)[:, body])
        if solid:
            draw_polyline(surf, pts, color, 2)
        else:
            for i in range(0, n - 1, 4):
                draw_polyline(surf, pts[i:i + 3], color, 2)
        if arrows:
            seg = np.hypot(*(pts[1:] - pts[:-1]).T)
            cum = np.concatenate([[0.0], np.cumsum(seg)])
            gap = ui.px(90)
            for target in np.arange(gap * 0.6, cum[-1], gap):
                i = int(np.searchsorted(cum, target))
                if i <= 0 or i >= n:
                    continue
                p, q = pts[i - 1], pts[i]
                d = q - p
                L = float(np.hypot(*d))
                if L <= 0 or not (0 <= q[0] < surf.get_width() and 0 <= q[1] < surf.get_height()):
                    continue
                u = d / L
                k = ui.px(9)
                left = q - k * u + 0.6 * k * np.array([-u[1], u[0]])
                right = q - k * u - 0.6 * k * np.array([-u[1], u[0]])
                pygame.draw.polygon(surf, color, [tuple(q), tuple(left), tuple(right)])
        if labels and step > 0:
            first = t0 + step * math.ceil((t_from - t0) / step + 1e-9)
            for tt in np.arange(first, t_to + 1.0, step)[:12]:
                p = self.cam.to_screen(eph.positions(tt)[body])
                if not (0 <= p[0] < surf.get_width() and 0 <= p[1] < surf.get_height()):
                    continue
                pygame.draw.circle(surf, color, (int(p[0]), int(p[1])), ui.px(4))
                pygame.draw.circle(surf, BG, (int(p[0]), int(p[1])), ui.px(2))
                ui.blit(surf, self._tick_label(tt - t0), (p[0] + ui.px(7), p[1] + ui.px(3)), "tiny", color)


HELP_TEXT = [
    ("GOAL", [
        "Destroy the target, or knock it out of its orbit, with your five shots.",
        "The red circle around the target is its HITBOX - big on purpose.",
        "  Bullseye (inner circle) or a real impact: full damage; shatters it if",
        "  the impact energy beats its integrity.",
        "  Anywhere else in the hitbox: partial damage, more near the centre.",
        "If your shot's gravity bends the target's orbit enough, that wins too.",
    ]),
    ("AIMING", [
        "Dashed arrows show where the target is going. Dots on its path and on",
        "  your tracking line mark the same times (+30 d, +60 d...): make your",
        "  shot and the target reach the same spot at the same time.",
        "Every shot is fired from the same moment: after a miss, time rewinds,",
        "  your old shots stay drawn, and a dashed line shows where the target",
        "  was when you passed closest. Correct and fire again. Damage stays.",
        "Masses and speeds are in things you know: 0.7 Moons, 1.5 x ISS speed...",
        "Click a value box to type: '2', '3 mars', '0.8 x earth', '-37.1' deg.",
        "Or: Up/Down speed, PgUp/PgDn mass, Left/Right direction (Shift finer),",
        "  [ ] date, hold W to wait, E Earth / P place a launch station.",
    ]),
    ("SCORE", [
        "1000 x (what the target can take / energy of ALL your shots)^(1/3).",
    ]),
    ("VIEW", [
        "Wheel zoom, drag pan, 1 overview, 2 launch site, 3 target, F11, Esc.",
        "During a flight: hold Space to speed up, S to skip.",
    ]),
]


class HelpOverlay:
    def __init__(self, app):
        self.app = app

    def handle(self, ev) -> bool:
        if ev.type == pygame.KEYDOWN or (ev.type == pygame.MOUSEBUTTONUP and ev.button == 1):
            self.app.help = None
            return True
        return ev.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEWHEEL)

    def draw(self, surf):
        ui = self.app.ui
        r = surf.get_rect()
        ui.veil(surf, (4, 6, 14, 200))
        lh = ui.px(19)
        n_lines = sum(len(b) + 2 for _, b in HELP_TEXT)
        h = min(r.h - ui.px(40), n_lines * lh + ui.px(80))
        box = pygame.Rect(0, 0, min(r.w - ui.px(40), ui.px(640)), h)
        box.center = r.center
        ui.panel(surf, box, PANEL, 248)
        y = box.y + ui.px(22)
        ui.blit(surf, "HOW TO PLAY", (box.centerx, y), "h1", TEXT, True, "midtop")
        y += ui.px(44)
        for title, lines in HELP_TEXT:
            ui.blit(surf, title, (box.x + ui.px(30), y), "small", ACCENT, True)
            y += lh
            for line in lines:
                ui.blit(surf, line, (box.x + ui.px(30), y), "small", TEXT)
                y += lh
            y += ui.px(8)
        ui.blit(surf, "press any key", (box.centerx, box.bottom - ui.px(14)), "tiny", FAINT, anchor="midbottom")


# =============================================================================
# The application
# =============================================================================

class App:
    def __init__(self, ui_scale: Optional[float] = None, fullscreen: bool = False,
                 size: Tuple[int, int] = (1360, 860)):
        auto = enable_hidpi()
        pygame.init()
        pygame.display.set_caption("Planet Breaker")
        info = pygame.display.Info()
        desk = (getattr(info, "current_w", 0) or 1920, getattr(info, "current_h", 0) or 1080)
        scale = ui_scale or auto
        self.windowed_size = (int(min(size[0] * scale, desk[0] * 0.92)),
                              int(min(size[1] * scale, desk[1] * 0.9)))
        self.fullscreen = False
        self.screen = pygame.display.set_mode(self.windowed_size, pygame.RESIZABLE)
        if fullscreen:
            self.toggle_fullscreen()
        self.base_scale = scale
        self.ui = UI(1.0)
        self.ui = UI(self._fit_scale())
        self.save = SaveData()
        self.sounds = Sounds(self.save.sound)
        self.world = WorldView(self)
        self.clock = pygame.time.Clock()
        self.running = True
        self.help: Optional[HelpOverlay] = None
        self.scene: Scene = TitleScene(self)

    def goto(self, scene: Scene):
        self.scene = scene

    def quit(self):
        self.running = False

    def show_help(self):
        self.help = HelpOverlay(self)

    def toggle_fullscreen(self):
        try:
            if self.fullscreen:
                self.screen = pygame.display.set_mode(self.windowed_size, pygame.RESIZABLE)
            else:
                self.windowed_size = self.screen.get_size()
                self.screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
            self.fullscreen = not self.fullscreen
        except Exception:
            self.screen = pygame.display.set_mode(self.windowed_size, pygame.RESIZABLE)
            self.fullscreen = False
        self._resized()

    def _fit_scale(self) -> float:
        """The requested UI scale, reduced if the window is too small for it."""
        w, h = self.screen.get_size()
        return max(0.7, min(self.base_scale, h / 740.0, w / 1120.0))

    def _resized(self):
        self.screen = pygame.display.get_surface()
        if not hasattr(self, "ui"):
            return
        scale = self._fit_scale()
        if abs(scale - self.ui.scale) > 1e-3:
            self.ui = UI(scale)
        if hasattr(self, "scene"):
            self.scene.layout()

    def run(self, max_frames: int = 0):
        frames = 0
        resize_events = {pygame.VIDEORESIZE}
        if hasattr(pygame, "WINDOWSIZECHANGED"):
            resize_events.add(pygame.WINDOWSIZECHANGED)
        while self.running:
            dt = min(self.clock.tick(FPS) / 1000.0, 0.1)
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    self.running = False
                elif ev.type in resize_events:
                    if ev.type == pygame.VIDEORESIZE and not self.fullscreen:
                        surf = pygame.display.get_surface()
                        if surf is None or surf.get_size() != tuple(ev.size):
                            self.screen = pygame.display.set_mode(ev.size, pygame.RESIZABLE)
                    self._resized()
                elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_F11:
                    self.toggle_fullscreen()
                elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button in (4, 5):
                    continue                     # wheel: handled via MOUSEWHEEL
                elif ev.type == pygame.MOUSEBUTTONUP and ev.button in (4, 5):
                    continue
                elif self.help is not None:
                    self.help.handle(ev)
                else:
                    self.scene.handle(ev)
            try:
                self.scene.update(dt)
            except Exception as exc:          # never take the window down with us
                self._report(exc)
            try:
                self.scene.draw(self.screen)
                if self.help is not None:
                    self.help.draw(self.screen)
            except Exception as exc:
                self._report(exc)
            pygame.display.flip()
            frames += 1
            if max_frames and frames >= max_frames:
                break
        pygame.quit()

    def _report(self, exc):
        import traceback
        now = time.monotonic()
        if now - getattr(self, "_last_report", 0.0) > 2.0:
            traceback.print_exc()
            self._last_report = now
        if isinstance(self.scene, PlayScene):
            sc = self.scene
            sc.planner = None
            sc.pred = None
            sc.state = "aim" if sc.state != "result" else sc.state
            sc._toast(f"Something went wrong ({type(exc).__name__}); the shot was reset.", 5)


# =============================================================================
# Self-test (no window needed)
# =============================================================================

def run_selftest() -> int:
    checks = []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    eph = Ephemeris()
    P, V = eph.state(EPOCH_T)
    r_e = float(np.hypot(*P[EARTH])) / AU
    check("Earth ~1 AU from the Sun", 0.98 < r_e < 1.02, f"{r_e:.4f} AU")
    ts = EPOCH_T + np.linspace(0, 40 * DAY, 400)
    dm = np.hypot(*(eph.positions(ts)[:, MOON] - eph.positions(ts)[:, EARTH]).T)
    check("Moon 356k-407k km from Earth", dm.min() > 350e6 and dm.max() < 410e6,
          f"{dm.min() / 1e3:,.0f}-{dm.max() / 1e3:,.0f} km")
    # Velocity consistency: finite difference of positions.
    dt = 60.0
    fd = (eph.positions(EPOCH_T + dt) - eph.positions(EPOCH_T - dt)) / (2 * dt)
    err = float(np.max(np.hypot(*(fd - V).T)[1:]))
    check("Velocities match positions", err < 0.05, f"max error {err:.2e} m/s")

    # The interpolation table agrees with the exact ephemeris.
    tab = eph.table()
    tt = EPOCH_T + np.random.default_rng(1).uniform(0, 30 * YEAR, 300)
    tab_err = max(float(np.max(np.hypot(*(tab.positions(x) - eph.positions(x)).T))) for x in tt)
    check("Fast ephemeris table accurate", tab_err < 100.0, f"max error {tab_err:.1f} m")

    # Integrator: circular orbit around the Sun alone for one year.
    solo = Ephemeris()
    solo.alive[1:] = False
    v_c = math.sqrt(G * BODIES[SUN].mass / AU)
    f = Flight(solo, 0.0, [[AU, 0.0]], [[0.0, v_c]], 1.0, YEAR, SUN, store=True)
    while not f.advance(1.0):
        pass
    r_end = float(np.hypot(*f.r[0])) / AU
    check("Integrator keeps a circular orbit", abs(r_end - 1) < 1e-8, f"r = {r_end:.12f} AU, "
          f"{f.steps} steps")

    # Too slow to escape: falls back to Earth.
    pred = Prediction(eph, MARS, ShotParams(EPOCH_T, 0.3, 10.0e3, 1e6), 5 * DAY)
    while not pred.advance(1.0):
        pass
    check("Sub-escape shot falls back to Earth", pred.kind == "other" and pred.hit_body == EARTH,
          f"{pred.kind}, body {pred.hit_body}")

    # A shot at 300 km/s cannot tunnel through the Moon.
    P0, V0 = eph.state(EPOCH_T)
    rm = P0[MOON]
    start = rm + np.array([-3e8, 0.0])
    flight = Flight(eph, EPOCH_T, [start], [V0[MOON] + np.array([300e3, 0.0])], 1e3,
                    EPOCH_T + 3 * DAY, MOON)
    while not flight.advance(1.0):
        pass
    check("No tunnelling at 300 km/s", flight.hit_body[0] == MOON,
          f"hit body {flight.hit_body[0]}")

    # Auto-aim and minimum mass for the Moon and Mars.
    for target, speed, horizon in ((MOON, 12.0e3, 30 * DAY), (MARS, 13.0e3, 3 * YEAR)):
        t0 = time.perf_counter()
        planner = Planner(eph, target, ShotParams(EPOCH_T, 0.0, speed, 1e18), horizon,
                          (1e8, 1e28))
        while not planner.advance(1.0):
            pass
        took = time.perf_counter() - t0
        p = planner.prediction
        name = BODIES[target].name
        ok = planner.success and p is not None and p.kind == "hit" and p.energy >= p.U
        detail = (f"{len(planner.solutions)} solutions, {took:.1f} s; " +
                  (f"{p.params.mass:.3g} kg at {speed / 1e3:.1f} km/s hits at "
                   f"{p.v_imp / 1e3:.2f} km/s, E/U = {p.energy / p.U:.3f}, "
                   f"score {p.score_if_destroyed()}" if p and p.kind == "hit" else planner.message))
        check(f"Solver finds a breaking shot: {name}", ok, detail)

    # Absorbing a shot conserves momentum and keeps a bound orbit.
    e2 = Ephemeris()
    Pm, Vm = e2.state(EPOCH_T)
    m_shot = 1e22
    v_new = (e2.mass[MARS] * Vm[MARS] + m_shot * (Vm[MARS] + np.array([3e3, 0.0]))) / (e2.mass[MARS] + m_shot)
    e2.add_mass(MARS, m_shot, slug_radius(m_shot))
    ok = e2.set_orbit_from_state(MARS, EPOCH_T, Pm[MARS], v_new)
    P2, V2 = e2.state(EPOCH_T)
    check("New orbit passes through the impact state", ok and
          float(np.hypot(*(P2[MARS] - Pm[MARS]))) < 1.0 and
          float(np.hypot(*(V2[MARS] - v_new))) < 1e-3)

    # Hitbox: a shot aimed 8 radii off Mars's centre counts as a hit, and the
    # impact speed is worked out at the real surface (faster than at entry).
    e3 = Ephemeris()
    P3, V3 = e3.state(EPOCH_T)
    R_m = e3.radius[MARS]
    start = P3[MARS] + np.array([-4e8, 8 * R_m])
    p3 = Prediction.__new__(Prediction)
    Prediction.__init__(p3, e3, MARS, ShotParams(EPOCH_T, 0.0, 0.0, 1e6), 30 * DAY)
    p3.flight = Flight(e3, EPOCH_T, [start], [V3[MARS] + np.array([5e3, 0.0])], 1e6,
                       EPOCH_T + 30 * DAY, MARS, store=True)
    while not p3.advance(1.0):
        pass
    check("Hitbox catches a shot at 8 radii", p3.kind == "hit" and not p3.direct and p3.v_imp > p3.v_entry,
          f"graze: entry {p3.v_entry / 1e3:.2f} km/s -> {p3.v_imp / 1e3:.2f} km/s at closest approach")

    # A station shot at zero launch speed just keeps orbiting the Sun.
    site = (1.3 * AU, 0.4 * AU)
    r0, v0 = launch_states(e3, EPOCH_T, [0.0], 0.0, 1.0, site)
    solo2 = Ephemeris()
    solo2.alive[1:] = False
    f2 = Flight(solo2, EPOCH_T, r0, v0, 1.0, EPOCH_T + 200 * DAY, SUN)
    while not f2.advance(1.0):
        pass
    drift = abs(float(np.hypot(*f2.r[0])) / float(np.hypot(*site)) - 1)
    check("Station orbit is circular", drift < 1e-7, f"radius drift {drift:.1e}")

    # The shot's gravity: a Jupiter-mass slug passing Mars at 40 hitboxes
    # gives it ~2 G m / (b v) (the impulse approximation).
    e4 = Ephemeris()
    P4, V4 = e4.state(EPOCH_T)
    b_imp = 1.5 * hitbox_radius(e4.radius[MARS], MARS)          # passes just outside the hitbox
    v_rel = 60e3
    p4 = Prediction.__new__(Prediction)
    Prediction.__init__(p4, e4, MARS, ShotParams(EPOCH_T, 0.0, 0.0, BODIES[JUPITER].mass), 40 * DAY)
    p4.flight = Flight(e4, EPOCH_T, [P4[MARS] + np.array([-v_rel * 20 * DAY, b_imp])],
                       [V4[MARS] + np.array([v_rel, 0.0])], BODIES[JUPITER].mass, EPOCH_T + 40 * DAY,
                       MARS, store=True)
    while not p4.advance(1.0):
        pass
    kick = float(np.hypot(*p4.kick[MARS]))
    expect = 2 * G * BODIES[JUPITER].mass / (b_imp * v_rel)
    check("Gravitational kick ~ 2Gm/(bv)", p4.kind == "miss" and abs(kick / expect - 1) < 0.2,
          f"{kick:.0f} m/s vs {expect:.0f} m/s")

    # Knock-out rule.
    Pk, Vk = e4.state(EPOCH_T)
    rr, vv = Pk[MARS], Vk[MARS]
    u = vv / np.hypot(*vv)
    kinds = [e4.orbit_change(MARS, EPOCH_T, rr, vv + dv * u)[0] for dv in (100.0, 4e3, 30e3)]
    check("Knock-out rule: kept / knocked / unbound", kinds == ["kept", "knocked", "unbound"], str(kinds))

    # Dead-on vs graze: aimed at the centre it strikes; aimed 10 radii off it
    # only grazes (closest approach between the surface and the hitbox).
    def entry_shot(offset_radii, m=1e20, v_rel=8e3):
        e5 = Ephemeris()
        P5, V5 = e5.state(EPOCH_T)
        R5 = e5.radius[MARS]
        pr = Prediction(e5, MARS, ShotParams(EPOCH_T, 0.0, 0.0, m), 30 * DAY)
        pr.flight = Flight(e5, EPOCH_T, [P5[MARS] + np.array([-3e8, offset_radii * R5])],
                           [V5[MARS] + np.array([v_rel, 0.0])], m, EPOCH_T + 30 * DAY, MARS, store=True)
        while not pr.advance(1.0):
            pass
        return pr, R5
    pd, R5 = entry_shot(0.0)
    pg, _ = entry_shot(10.0)
    H5 = hitbox_radius(R5, MARS)
    po, _ = entry_shot(0.8 * H5 / R5)
    # Dead-on: the surface speed follows from energy conservation.
    e7 = Ephemeris()
    r_in = float(np.hypot(*(pd.flight.hit_pos[0] - e7.positions(pd.t_hit)[MARS])))
    mu7 = G * (e7.mass[MARS] + 1e20)
    r_s = R5 + slug_radius(1e20)
    expect = math.sqrt(pd.v_entry ** 2 + 2 * mu7 * (1 / r_s - 1 / r_in))
    check("Dead-on impact speed at the surface", abs(pd.v_imp / expect - 1) < 1e-9,
          f"entry {pd.v_entry / 1e3:.2f} -> surface {pd.v_imp / 1e3:.2f} km/s")
    check("Hit zones: direct / bullseye / outer",
          (pd.zone, pg.zone, po.zone) == ("direct", "bullseye", "outer")
          and GRAZE_MIN <= po.graze_factor <= GRAZE_MAX,
          f"outer hit at {po.q / H5:.0%} of the hitbox deals {po.graze_factor:.0%} of its energy")

    # The graze's flyby kick matches a direct two-body integration.
    m6 = 0.3 * BODIES[MARS].mass
    pk, _ = entry_shot(10.0, m6)
    e6 = Ephemeris()
    P6 = e6.positions(pk.t_hit)
    M6 = e6.mass[MARS]
    mu6 = G * (M6 + m6)

    def run_out(h6):
        """Leapfrog the relative two-body orbit from the hitbox entry, forward
        (h6 > 0) or backward in time, until 2000 radii out; v there."""
        r = pk.flight.hit_pos[0] - P6[MARS]
        v = pk.flight.hit_vrel[0].copy()
        for _ in range(2_000_000):
            a = -mu6 * r / float(np.hypot(*r)) ** 3
            v += 0.5 * h6 * a
            r += h6 * v
            a = -mu6 * r / float(np.hypot(*r)) ** 3
            v += 0.5 * h6 * a
            if float(np.hypot(*r)) > 2000 * R5 and float(r @ v) * h6 > 0:
                break
        return v
    v_out, v_in = run_out(20.0), run_out(-20.0)
    kick_num = -(m6 / (M6 + m6)) * (v_out - v_in)
    err = float(np.hypot(*(kick_num - pk.flyby_kick))) / float(np.hypot(*pk.flyby_kick))
    check("Graze kick matches integration", err < 0.02,
          f"{float(np.hypot(*pk.flyby_kick)):.1f} vs {float(np.hypot(*kick_num)):.1f} m/s ({err:.1%})")

    check("Score: lighter and slower = more",
          shot_score(1e30, 1e20, 20e3) > shot_score(1e30, 1e21, 20e3) > shot_score(1e30, 1e21, 40e3))

    width = max(len(c[0]) for c in checks)
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<{width}}  {detail}")
    passed = all(c[1] for c in checks)
    print("\nAll checks passed." if passed else "\nSome checks FAILED.")
    return 0 if passed else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Planet Breaker - a real-physics planet-shooting game.")
    parser.add_argument("--selftest", action="store_true", help="run the physics checks and exit")
    parser.add_argument("--ui-scale", type=float, default=None,
                        help="text/UI size multiplier (default: your display scaling)")
    parser.add_argument("--fullscreen", action="store_true", help="start in fullscreen (F11 toggles)")
    parser.add_argument("--size", default="1360x860", help="window size at 100%% scaling, e.g. 1600x900")
    parser.add_argument("--frames", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.selftest:
        return run_selftest()
    if pygame is None:
        print("Planet Breaker needs pygame:  pip install pygame numpy")
        return 1
    try:
        w, h = (int(v) for v in args.size.lower().split("x"))
    except ValueError:
        parser.error("--size must look like 1360x860")
    App(ui_scale=args.ui_scale, fullscreen=args.fullscreen, size=(w, h)).run(max_frames=args.frames)
    return 0


if __name__ == "__main__":
    sys.exit(main())