#!/usr/bin/env python3
r"""
PLANET BREAKER
==============
A planet-shooting game on real Newtonian physics.

You run a mass driver on Earth.  Each level names a target - the Moon,
Mars, Venus, Mercury, Jupiter, Saturn, Uranus, Neptune or Pluto - and you
get three shots to destroy it.  You choose the shot's MASS, its launch
SPEED and DIRECTION, and the launch DATE.  Gravity does the rest.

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

If E < U the planet survives: it swallows the shot, gets heavier and its
orbit changes (momentum is conserved), which makes the next shot harder.


SCORING
-------
Lighter and slower shots score more:

        score = 1000 * (U / E_launch)^(1/3),     E_launch = 1/2 m v_launch^2

E_launch is the kinetic energy you gave the shot at launch, so the score
measures how much destruction you got per joule you spent.  Brute force
scores badly.  The good shots let physics supply the energy:

  * The Sun's gravity.  A shot falling toward the Sun speeds up, so inner
    planets can be hit much faster than you launched.
  * The target's own motion.  Impact speed is relative: meeting a planet
    head-on adds its orbital speed to yours.
  * The target's gravity.  Every shot arrives at least at the planet's
    escape speed.
  * Launch windows.  Waiting for the right planetary alignment can cut the
    launch speed you need.

A shot that falls back to Earth, burns up in the Sun or misses is lost.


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
  Left / Right            rotate aim  (Shift fine, Ctrl finer, both finest)
  Up / Down               launch speed (Shift fine, Ctrl coarse)
  PgUp / PgDn             shot mass   (Shift fine)
  [ / ]                   launch date -1 / +1 day (Shift: 30 days)
  hold W                  wait (time runs until you let go)
  A                       auto-aim: targeting computer finds a hitting
                          direction and the smallest mass that breaks
                          the target at your chosen speed and date
  M                       smallest mass for the current trajectory
  Tab                     next auto-aim solution
  Space / Enter           FIRE
  1 / 2 / 3               view: overview / Earth / target
  During the flight:      hold Space to speed up, S to skip
  Esc                     pause menu          F11  fullscreen
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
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


def binding_energy(mass: float, radius: float) -> float:
    """Gravitational binding energy of a uniform sphere, 3 G M^2 / (5 R) [J]."""
    return 0.6 * G * mass * mass / max(radius, 1.0)


def slug_radius(mass: float) -> float:
    """Radius of a shot: rock (3000 kg/m^3), or gas-giant density when huge."""
    rho = 3000.0 if mass < 3e26 else 1300.0
    return (3.0 * max(mass, 1.0) / (4.0 * math.pi * rho)) ** (1.0 / 3.0)


def shot_score(U: float, mass: float, speed: float) -> int:
    """Points for destroying a body of binding energy U: 1000 (U / E_launch)^(1/3)."""
    e_launch = 0.5 * max(mass, 1.0) * max(speed, 1.0) ** 2
    return int(round(1000.0 * (U / e_launch) ** (1.0 / 3.0)))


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
        k = _EMB if body == EARTH else ORBIT_OF_BODY.get(body)
        if k is None:
            return None
        a, e, w, _ = (v[k] for v in self._elements(t))
        E = np.linspace(0.0, 2.0 * math.pi, n)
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
STEP_ETA = 0.25             # a step may close at most this fraction of a gap
ESCAPE_DISTANCE = 150 * AU


def launch_states(eph: Ephemeris, t0: float, angles_rel, speed: float, mass: float = 0.0):
    """Start states for shots fired straight up from Earth's mass driver.

    angles_rel are measured from the direction of Earth's orbital motion
    (0 = prograde, +90 deg = toward the Sun, 180 = retrograde, -90 = outward),
    counter-clockwise.  speed is relative to Earth.  A radial launch keeps
    the departure straight, so the shot leaves along its aim direction.
    The shot starts clear of Earth by its own radius (a big slug is big).
    """
    P, V = eph.state(t0)
    ve = V[EARTH]
    ang = math.atan2(ve[1], ve[0]) + np.atleast_1d(np.asarray(angles_rel, dtype=float))
    u = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    r0 = P[EARTH] + (eph.radius[EARTH] + LAUNCH_ALTITUDE + slug_radius(mass) if mass else
                     eph.radius[EARTH] + LAUNCH_ALTITUDE) * u
    v0 = V[EARTH] + speed * u
    return r0, v0


def prograde_angle(eph: Ephemeris, t: float) -> float:
    """World angle of Earth's velocity at time t (the aim reference)."""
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
                 target: int, rtol: float = PREDICT_RTOL, store: bool = False):
        self.eph = eph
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
        self.rsum2 = np.where(alive, (eph.radius + rs) ** 2, -1.0)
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
        self.path_t = [self.t]
        self.path_r = [self.r[0].copy()]
        self.path_v = [self.v[0].copy()]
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
        gone = (np.hypot(*rn.T) > self.escape_r) & (np.einsum("kj,kj->k", rn, vn) > 0) & ~did_hit
        if gone.any():
            self.end_reason[idx[gone]] = 3
            self.active[idx[gone]] = False
        self.t = t + h
        self.P, self.V = P1, V1
        self.steps += 1
        if self.store:
            if did_hit[0]:
                s = float(s_first[0])
                self.path_t.append(t + s * h)
                self.path_r.append(r[0] + s * (rn[0] - r[0]))
                self.path_v.append((1 - s) * v[0] + s * vn[0])
            else:
                self.path_t.append(self.t)
                self.path_r.append(rn[0].copy())
                self.path_v.append(vn[0].copy())
        if not self.active.any() or self.t >= self.t_end:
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
    angle: float         # aim, radians from prograde (counter-clockwise)
    speed: float         # launch speed relative to Earth [m/s]
    mass: float          # kg

    def copy(self) -> "ShotParams":
        return ShotParams(self.t0, self.angle, self.speed, self.mass)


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
        r0, v0 = launch_states(eph, params.t0, [params.angle], params.speed, params.mass)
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
        self.closest = math.inf
        self.t_closest = math.nan
        self.t_play_end = params.t0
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

    def _finalize(self):
        f, eph, T = self.flight, self.eph, self.target
        self.done = True
        self.hit_body = int(f.hit_body[0])
        self.closest = float(f.c_d[0])
        self.t_closest = float(f.c_t[0])
        if self.hit_body >= 0:
            self.t_hit = float(f.hit_t[0])
            self.v_imp_vec = f.hit_vrel[0].copy()
            self.v_imp = float(np.hypot(*self.v_imp_vec))
            b = self.hit_body
            self.energy = collision_energy(self.params.mass, eph.mass[b], self.v_imp)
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

    def score_if_destroyed(self) -> int:
        if self.kind != "hit":
            return 0
        return shot_score(self.U, self.params.mass, self.params.speed)


@dataclass
class Solution:
    angle: float
    t_arrival: float
    v_rel: float


class AimSolver:
    """Targeting computer: every launch direction that hits the target.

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
                 enough: int = 3):
        """center/half_width: search only a small fan of directions around
        `center` (re-aiming after a small change) instead of all 360 deg."""
        self.eph, self.target, self.t0 = eph, target, t0
        self.speed, self.mass, self.horizon = speed, mass, horizon
        self.enough = enough
        P = eph.positions(t0)
        self.earth0 = P[EARTH].copy()
        self.threshold = max(0.3 * float(np.hypot(*(P[target] - P[EARTH]))),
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
        r0, v0 = launch_states(self.eph, self.t0, angles, self.speed, self.mass)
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
                if np.sign(b[i]) != np.sign(b[j]) or hit[i] or hit[j]:
                    brackets.append({
                        "a": self.angles[i], "b": self.angles[i] + step,
                        "ba": b[i], "bb": b[j], "ha": bool(hit[i]), "hb": bool(hit[j]),
                        "t_enc": float(np.nanmax([ct[i], ct[j]])),
                        "score": float(min(self.cur.c_d[i], self.cur.c_d[j]))})
            brackets.sort(key=lambda d: d["score"])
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

    MAX_ROUNDS = 8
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
                                enough=4 if self.alternatives else 1)

    def _reaim(self, wide: bool = False):
        self.stage = "reaim"
        self.reaim_wide = wide
        self.solver = AimSolver(self.eph, self.target, self.params.t0, self.params.speed,
                                self.params.mass, self.horizon, center=self.params.angle,
                                half_width=self.REAIM_WIDTHS[1 if wide else 0], enough=1)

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
            if pred.kind != "hit":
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


# =============================================================================
# Levels
# =============================================================================

@dataclass(frozen=True)
class Level:
    target: int
    blurb: str
    speed: float          # suggested launch speed [m/s]
    horizon: float        # how far ahead the targeting computer looks [s]
    stars: Tuple[int, int]  # scores for 2 and 3 stars (1 star = destroyed).  Calibrated by
                            # sweeping launch speeds with auto-aim on the epoch date: 3 stars
                            # = the best of that sweep, 2 = halfway from the default plan.


LEVELS: List[Level] = [
    Level(MOON, "Our neighbour, 384,000 km out. Your shot fights Earth's gravity "
                "the whole way, and so does a heavy slug.", 12.0e3, 20 * DAY, (820, 990)),
    Level(MARS, "The classic transfer. A launch window opens every 26 months - "
                "and one is open right now.", 13.0e3, 2.5 * YEAR, (1090, 1150)),
    Level(MERCURY, "Fall toward the Sun and let it speed your shot up. Small, fast "
                   "and hard to catch.", 16.0e3, 2.0 * YEAR, (1595, 1745)),
    Level(VENUS, "Earth's twin is heavy: breaking it takes a planet-sized slug, "
                 "and that slug still has to escape Earth.", 20.0e3, 2.0 * YEAR, (975, 1265)),
    Level(JUPITER, "The king: 10,000 times Earth's binding energy. Only speed "
                   "makes it breakable.", 250.0e3, 3.0 * YEAR, (1080, 1105)),
    Level(SATURN, "Light for its size - a gas giant you could float in water. "
                  "Still a fortress.", 250.0e3, 4.0 * YEAR, (965, 985)),
    Level(URANUS, "An ice giant 19 AU away. Months of flight even at 250 km/s.",
          250.0e3, 5.0 * YEAR, (1021, 1023)),
    Level(NEPTUNE, "The last giant, 30 AU out. Aim well: light takes four hours "
                   "to get there.", 250.0e3, 6.0 * YEAR, (960, 980)),
    Level(PLUTO, "A 1,200 km ball of ice 34 AU away. Easy to break - if you can "
                 "hit it.", 120.0e3, 6.0 * YEAR, (860, 970)),
]

SHOTS_PER_LEVEL = 3
SPEED_RANGE = (2.0e3, 1000.0e3)       # m/s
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


def fmt_mass(kg: float) -> str:
    for name, ref in (("Jupiter", BODIES[JUPITER].mass), ("Earth", BODIES[EARTH].mass),
                      ("Moon", BODIES[MOON].mass)):
        if kg >= 0.05 * ref:
            return f"{kg:.3g} kg  ({kg / ref:.3g} {name})"
    return f"{kg:.3g} kg"


def fmt_dist(m: float) -> str:
    if not math.isfinite(m):
        return "-"
    if m >= 0.01 * AU:
        return f"{m / AU:,.3f} AU"
    return f"{m / 1000:,.0f} km"


def fmt_span(s: float) -> str:
    s = abs(s)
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


def draw_polyline(surf, pts, color, width: int = 1, clip=None):
    """Draw screen points, dropping wild coordinates (pygame dislikes them)."""
    if len(pts) < 2:
        return
    w, h = surf.get_size()
    m = 4 * max(w, h)
    ok = (np.abs(pts[:, 0] - w / 2) < m) & (np.abs(pts[:, 1] - h / 2) < m)
    if ok.all():
        runs = [pts]
    else:
        breaks = np.flatnonzero(~ok)
        runs = [r if i == 0 else r[1:] for i, r in enumerate(np.split(pts, breaks))]
    for run in runs:
        if len(run) < 2:
            continue
        if width <= 1:
            pygame.draw.aalines(surf, color, False, run.tolist())
        else:
            pygame.draw.lines(surf, color, False, run.tolist(), width)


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
             labels: bool = True, highlight_alpha: float = 1.0):
        ui = self.app.ui
        surf.blit(self._starfield(surf.get_size()), (0, 0))
        clip = surf.get_clip()
        surf.set_clip(cam.rect)
        P = eph.positions(t)
        scr = cam.to_screen(P)
        # Orbits.
        for b in range(1, N_BODIES):
            if not eph.alive[b]:
                continue
            rel = self._orbit(eph, b, t)
            if rel is None:
                continue
            parent = BODIES[b].parent
            a_px = float(np.max(np.hypot(*rel.T))) * cam.scale
            if a_px < 6:
                continue
            col = lerp_color(BG, BODIES[b].color, 0.55 if b == target else 0.28)
            draw_polyline(surf, cam.to_screen(rel + P[parent]), col)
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
        ui.blit(surf, "Three shots per target. Lighter, slower shots score more.",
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
    """One level: aim, fire, watch, repeat."""

    def __init__(self, app, level_index: int):
        super().__init__(app)
        self.level_index = level_index
        self.level = LEVELS[level_index]
        self.T = self.level.target
        self.eph = Ephemeris()
        self.cam = Camera(app.screen.get_rect())
        self.t_min = EPOCH_T                  # earliest launch (now)
        self.t_launch = EPOCH_T
        self.angle = 0.0                      # radians from prograde
        self.speed = self.level.speed
        self.mass = 1e20
        self.shots_left = SHOTS_PER_LEVEL
        self.shots_fired = 0
        self.state = "aim"                    # aim | flight | outcome | result
        self.pred: Optional[Prediction] = None
        self.stale: Optional[Prediction] = None
        self.dirty_at = 0.0
        self.planner: Optional[Planner] = None
        self.planner_note = ""
        self.solutions: List[Solution] = []
        self.sol_index = 0
        self.fire_pending = False
        self.wait_time = 0.0
        self.keyrep = KeyRepeat()
        self.drag_start = None
        self.dragging = False
        self.banner: Optional[Banner] = None
        self.effects: List[Tuple[Explosion, Callable[[], np.ndarray]]] = []
        self.debris: List[Debris] = []
        self.flash = 0.0
        self.result = None
        self.paused = False
        self.toast = ("", 0.0)
        self.world_t = self.t_launch
        self.overlay_buttons: List[Button] = []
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
        self.btn_date = [Button("-30d", lambda: self._shift_date(-30 * DAY), size="small"),
                         Button("-1d", lambda: self._shift_date(-DAY), size="small"),
                         Button("+1d", lambda: self._shift_date(DAY), size="small"),
                         Button("+30d", lambda: self._shift_date(30 * DAY), size="small")]
        self.btn_wait = Button("WAIT", lambda: None, size="small", hint="hold W", hold=True)
        self.btn_now = Button("NOW", lambda: self._set_date(self.t_min), size="small")
        self.btn_auto = Button("AUTO-AIM", self.auto_aim, "primary", hint="A")
        self.btn_minmass = Button("MIN MASS", self.min_mass, "normal", hint="M")
        self.btn_next = Button("NEXT ROUTE", self.next_solution, "normal", hint="Tab", size="small")
        self.btn_fire = Button("FIRE", self.fire, "fire", hint="Space", size="h2")
        self.btn_menu = Button("MENU", self.open_pause, "ghost", hint="Esc", size="small")
        self.btn_help = Button("HELP", app.show_help, "ghost", hint="H", size="small")
        self.widgets = ([self.speed_slider, self.mass_slider, self.dial, self.btn_wait, self.btn_now,
                         self.btn_auto, self.btn_minmass, self.btn_next, self.btn_fire,
                         self.btn_menu, self.btn_help] + self.btn_date)

    def layout(self):
        ui = self.app.ui
        r = self.app.screen.get_rect()
        self.top_h = ui.px(50)
        pw = min(ui.px(370), r.w // 3)
        self.panel = pygame.Rect(r.w - pw - ui.px(10), self.top_h + ui.px(8), pw,
                                 r.h - self.top_h - ui.px(18))
        self.cam.rect = pygame.Rect(0, self.top_h, self.panel.x - ui.px(6), r.h - self.top_h)
        self.btn_menu.rect = pygame.Rect(ui.px(10), ui.px(9), ui.px(98), ui.px(32))
        self.btn_help.rect = pygame.Rect(ui.px(114), ui.px(9), ui.px(90), ui.px(32))
        # Panel contents, top to bottom.  If the window is short, the gaps
        # shrink first, then the dial, then the target block goes compact.
        p = self.panel.inflate(-ui.px(32), 0)
        x, w = p.x, p.w
        avail = self.panel.h - ui.px(20)
        fixed_rest = ui.px(16 + 46 + 46 + 24 + 54 + 82 + 100 + 48)
        n_gaps = 9
        self.compact = False
        dial = ui.px(104)
        gap = ui.px(12)
        need = fixed_rest + ui.px(70) + dial + n_gaps * gap
        if need > avail:
            gap = max(ui.px(4), (avail - (need - n_gaps * gap)) // n_gaps)
            need = fixed_rest + ui.px(70) + dial + n_gaps * gap
        if need > avail:
            dial = max(ui.px(64), dial - (need - avail))
            need = fixed_rest + ui.px(70) + dial + n_gaps * gap
        if need > avail:
            self.compact = True
        y = self.panel.y + ui.px(12)
        self.y_target = y
        y += ui.px(26 if self.compact else 70) + gap
        self.y_shot = y
        y += ui.px(16) + gap // 2
        self.y_speed = y
        self.speed_slider.rect = pygame.Rect(x, y + ui.px(24), w, ui.px(12))
        y += ui.px(46) + gap
        self.y_mass = y
        self.mass_slider.rect = pygame.Rect(x, y + ui.px(24), w, ui.px(12))
        y += ui.px(46) + gap
        self.y_dir = y
        self.dial.rect = pygame.Rect(x + ui.px(14), y + ui.px(22), dial, dial)
        y += ui.px(24) + dial + gap
        self.y_date = y
        bw = (w - ui.px(4) * 5) // 6
        yy = y + ui.px(24)
        for k, b in enumerate(self.btn_date):
            b.rect = pygame.Rect(x + k * (bw + ui.px(4)), yy, bw, ui.px(28))
        self.btn_wait.rect = pygame.Rect(x + 4 * (bw + ui.px(4)), yy, bw * 2 + ui.px(4), ui.px(28))
        self.btn_now.rect = pygame.Rect(p.right - ui.px(56), y - ui.px(2), ui.px(56), ui.px(22))
        y += ui.px(54) + gap
        self.y_comp = y
        half = (w - ui.px(8)) // 2
        self.btn_auto.rect = pygame.Rect(x, y + ui.px(20), half, ui.px(34))
        self.btn_minmass.rect = pygame.Rect(x + half + ui.px(8), y + ui.px(20), half, ui.px(34))
        self.y_comp_status = y + ui.px(60)
        self.btn_next.rect = pygame.Rect(p.right - ui.px(118), self.y_comp_status - ui.px(2), ui.px(118), ui.px(24))
        y += ui.px(82) + gap
        self.y_pred = y
        self.btn_fire.rect = pygame.Rect(x, self.panel.bottom - ui.px(58), w, ui.px(48))
        self._layout_overlay()

    # ----------------------------------------------------------- parameters

    def _params(self) -> ShotParams:
        return ShotParams(self.t_launch, self.angle, self.speed, self.mass)

    def _invalidate(self, keep_solutions: bool = False):
        if self.pred is not None and self.pred.done:
            self.stale = self.pred
        self.pred = None
        self.dirty_at = time.monotonic()
        if not keep_solutions:
            self.solutions = []
        if self.planner is not None:
            self.planner = None
            self.planner_note = "Cancelled."

    def _set_speed(self, v):
        v = float(min(max(v, SPEED_RANGE[0]), SPEED_RANGE[1]))
        if v != self.speed:
            self.speed = v
            self.speed_slider.value = v
            self._invalidate()

    def _set_mass(self, m):
        m = float(min(max(m, MASS_RANGE[0]), MASS_RANGE[1]))
        if m != self.mass:
            self.mass = m
            self.mass_slider.value = m
            self._invalidate(keep_solutions=True)

    def _set_angle(self, a):
        a = (a + math.pi) % (2 * math.pi) - math.pi
        if a != self.angle:
            self.angle = a
            self._invalidate(keep_solutions=True)

    def _set_world_angle(self, world):
        self._set_angle(world - prograde_angle(self.eph, self.t_launch))

    def _set_date(self, t):
        t = min(max(t, self.t_min), self.t_min + MAX_WAIT)
        if t != self.t_launch:
            self.t_launch = t
            self._invalidate()

    def _shift_date(self, dt):
        self._set_date(self.t_launch + dt)

    def escape_speed(self) -> float:
        rs = slug_radius(self.mass)
        return math.sqrt(2 * G * (self.eph.mass[EARTH] + self.mass) /
                         (self.eph.radius[EARTH] + LAUNCH_ALTITUDE + rs))

    # ----------------------------------------------------------- actions

    def auto_aim(self):
        if self.state != "aim":
            return
        self.planner = Planner(self.eph, self.T, self._params(), self.level.horizon, MASS_RANGE)
        self.planner_note = ""
        self.fire_pending = False

    def min_mass(self):
        if self.state != "aim":
            return
        pred = self.pred if self.pred is not None and self.pred.done else None
        if pred is None or pred.kind != "hit":
            self._toast("First get a trajectory that hits (AUTO-AIM finds one).")
            return
        self.planner = Planner(self.eph, self.T, self._params(), self.level.horizon, MASS_RANGE,
                               solve=False)
        self.planner_note = ""

    def next_solution(self):
        if self.state != "aim":
            return
        if len(self.solutions) > 1:
            self.sol_index = (self.sol_index + 1) % len(self.solutions)
            self.planner = Planner(self.eph, self.T, self._params(), self.level.horizon, MASS_RANGE,
                                   solutions=self.solutions, solution_index=self.sol_index, solve=False)
        else:
            self.planner = Planner(self.eph, self.T, self._params(), self.level.horizon, MASS_RANGE,
                                   alternatives=True)
            self.sol_index = 0
        self.planner_note = ""

    def fire(self):
        if self.state != "aim" or self.planner is not None:
            return
        if self.pred is None or not self.pred.done:
            self.fire_pending = True
            if self.pred is None:
                self.pred = Prediction(self.eph, self.T, self._params(), self.level.horizon)
            return
        self._start_flight()

    def view_overview(self, snap=False):
        P = self.eph.positions(self.t_launch)
        if self.T == MOON:
            self.cam.frame([P[EARTH] - 4.3e8, P[EARTH] + 4.3e8], snap=snap)
        else:
            pts = [P[SUN], P[EARTH], P[self.T]] if self.eph.alive[self.T] else [P[SUN], P[EARTH]]
            self.cam.frame(pts, margin=0.1, snap=snap)

    def view_body(self, b, half):
        P = self.eph.positions(self.world_t)
        self.cam.frame([P[b]], min_half=half)

    # ----------------------------------------------------------- flight

    def _start_flight(self):
        pred = self.pred
        self.fire_pending = False
        self.shots_left -= 1
        self.shots_fired += 1
        self.flight_pred = pred
        ts, rs, vs = pred.path()
        t0, t_end = float(ts[0]), max(float(pred.t_play_end), float(ts[0]) + 60.0)
        body = pred.hit_body if pred.hit_body >= 0 else self.T
        if pred.kind in ("hit", "other"):
            t_enc = pred.t_hit
        elif math.isfinite(pred.t_closest) and pred.closest < 200 * self.eph.radius[self.T]:
            t_enc = pred.t_closest
        else:
            t_enc = t_end
        t_enc = min(max(t_enc, t0), t_end)
        # When does the approach start?  Last moment the shot was > 60 radii away.
        R = self.eph.radius[body] if body >= 0 else self.eph.radius[self.T]
        t_app = t0
        if body >= 0 and t_enc > t0:
            sel = ts <= t_enc
            if sel.sum() > 1:
                d = np.hypot(*(rs[sel] - self.eph.positions(ts[sel])[:, body]).T)
                far = np.flatnonzero(d > 60 * R)
                if far.size:
                    t_app = float(ts[sel][far[-1]])
        t_L = min(t0 + min(1.0 * DAY, 0.1 * (t_enc - t0)), t_app)
        segs = [(t0, t_L, 1.1), (t_L, t_app, 4.5), (t_app, t_enc, 2.6), (t_enc, t_end, 1.2)]
        self.segments = [(a, b, d) for a, b, d in segs if b - a > 1.0]
        if not self.segments:
            self.segments = [(t0, t_end, 1.0)]
        self.play_seg = 0
        self.play_age = 0.0
        self.flight_t = t0
        self.state = "flight"
        self.stale = None
        self.app.sounds.play("launch")
        self.cam.shake = self.app.ui.px(3)

    def _flight_update(self, dt):
        keys = pygame.key.get_pressed()
        mult = 5.0 if (keys[pygame.K_SPACE] or keys[pygame.K_RSHIFT] or keys[pygame.K_LSHIFT]) else 1.0
        self.play_age += dt * mult
        while self.play_seg < len(self.segments):
            a, b, d = self.segments[self.play_seg]
            if self.play_age < d:
                s = self.play_age / d
                if self.play_seg == 2:             # slow down into the impact
                    s = 1 - (1 - s) ** 1.7
                self.flight_t = a + (b - a) * s
                break
            self.play_age -= d
            self.play_seg += 1
        else:
            self.flight_t = self.segments[-1][1]
            self._resolve()
            return
        self.world_t = self.flight_t
        # Camera: keep the shot and whatever it is heading for in view.
        pred = self.flight_pred
        p = pred.position(self.flight_t)
        P = self.eph.positions(self.flight_t)
        focus = pred.hit_body if pred.hit_body >= 0 else self.T
        if self.play_seg == 0:
            self.cam.frame([P[EARTH], p], min_half=25 * self.eph.radius[EARTH])
        elif self.eph.alive[focus]:
            self.cam.frame([P[focus], p], min_half=6 * self.eph.radius[focus])
        else:
            self.cam.frame([p], min_half=2e9)

    def skip_flight(self):
        if self.state == "flight":
            self.flight_t = self.segments[-1][1]
            self.play_seg = len(self.segments)
            self.world_t = self.flight_t
            self._resolve()

    # ----------------------------------------------------------- outcome

    def _resolve(self):
        pred, eph, T = self.flight_pred, self.eph, self.T
        self.state = "outcome"
        self.outcome_age = 0.0
        self.world_t = pred.t_play_end if pred.kind not in ("hit", "other") else pred.t_hit
        win = False
        self.result = None
        b = pred.hit_body
        if pred.kind in ("hit", "other") and b >= 0:
            name = BODIES[b].name
            if b == SUN:
                self.banner = Banner("BURNED UP", "Your shot plunged into the Sun.", WARN)
                self.app.sounds.play("thud")
            elif b == EARTH:
                self.banner = Banner("FELL BACK", "Not fast enough to escape Earth's gravity.", WARN)
                self.app.sounds.play("thud")
            else:
                m, M, R = pred.params.mass, eph.mass[b], eph.radius[b]
                U = binding_energy(M, R)
                P, V = eph.state(pred.t_hit)
                v_shot = V[b] + pred.v_imp_vec
                v_cm = (M * V[b] + m * v_shot) / (M + m)
                anchor_body = b
                if pred.energy >= U:
                    self._destroy(b, pred.t_hit, P[b], v_cm, pred.energy - U, M + m)
                    if b == T:
                        win = True
                        self._win(pred, U)
                    else:
                        self.banner = Banner(f"{name.upper()} DESTROYED", "Wrong planet! The target survives.", WARN)
                else:
                    parent = BODIES[b].parent
                    eph.add_mass(b, m, slug_radius(m))
                    kept = eph.set_orbit_from_state(b, pred.t_hit, P[b] - P[parent], v_cm - V[parent])
                    if not kept:
                        self._destroy(b, pred.t_hit, P[b], v_cm, 0.0, M + m, ejected=True)
                        if b == T:
                            win = True
                            self._win(pred, U, ejected=True)
                        else:
                            self.banner = Banner(f"{name.upper()} EJECTED", "Knocked out of its orbit. Wrong planet!", WARN)
                    else:
                        pct = pred.energy / U
                        self.banner = Banner("ABSORBED" if b == T else f"HIT {name.upper()}",
                                             f"{pct:.0%} of the energy needed. {name} got heavier.",
                                             WARN if b == T else DIM)
                        ex = Explosion(self.app.ui, BODIES[b].color, big=False, seed=self.shots_fired)
                        tt = pred.t_hit
                        self.effects.append((ex, lambda bb=anchor_body: self.eph.positions(self.world_t)[bb]))
                        self.app.sounds.play("thud")
        elif pred.kind == "escaped":
            self.banner = Banner("LOST IN SPACE", "Your shot left the solar system.", WARN)
            self.app.sounds.play("fail")
        else:
            self.banner = Banner("MISSED", f"Closest approach {fmt_dist(pred.closest)}"
                                 f" ({pred.closest / eph.radius[T]:,.1f} radii).", WARN)
            self.app.sounds.play("fail")
        self.outcome_win = win
        self.t_min = self.world_t
        self.t_launch = self.world_t

    def _destroy(self, b, t, pos, v_cm, excess, mass, ejected=False):
        eph = self.eph
        R = eph.radius[b]
        if not ejected:
            v_spread = math.sqrt(2 * G * mass / R * 0.7 + max(0.0, excess) / mass)
            deb = Debris(eph, b, t, pos, v_cm, v_spread, seed=b + 17 * self.shots_fired)
            self.debris.append(deb)
            anchor = lambda d=deb: d.r.mean(axis=0)
            self.effects.append((Explosion(self.app.ui, BODIES[b].color, True, seed=b), anchor))
            self.flash = 1.0
            self.cam.shake = self.app.ui.px(16)
            self.app.sounds.play("boom")
        eph.destroy(b)

    def _win(self, pred, U, ejected=False):
        score = shot_score(U, pred.params.mass, pred.params.speed)
        lv = self.level
        new_best = self.app.save.record(lv, score)
        name = BODIES[self.T].name.upper()
        self.banner = Banner(f"{name} {'EJECTED' if ejected else 'DESTROYED'}!",
                             f"+{score:,} points", GOLD, 3.2)
        self.result = {"win": True, "score": score, "stars": stars_for(lv, score), "new_best": new_best,
                       "mass": pred.params.mass, "speed": pred.params.speed, "v_imp": pred.v_imp,
                       "E": pred.energy, "U": U, "flight": pred.t_hit - pred.params.t0,
                       "shot": self.shots_fired, "ejected": ejected}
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
                self.state = "aim"
                self.t_min = self.world_t
                self.t_launch = self.world_t
                self.angle = self.angle
                self._invalidate()
                self.view_overview()

    # ----------------------------------------------------------- overlays

    def open_pause(self):
        if self.state == "result":
            return
        if self.planner is not None:
            self.planner = None
            self.planner_note = "Cancelled."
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
            y = r.centery + ui.px(150)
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
        for w in (self.btn_menu, self.btn_help):
            if w.handle(ev, app):
                return
        if ev.type == pygame.KEYDOWN:
            self._key(ev)
            return
        if self.state == "aim":
            for w in self.widgets:
                if w in (self.btn_menu, self.btn_help):
                    continue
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
            self.view_body(EARTH, 60 * self.eph.radius[EARTH])
        elif k == pygame.K_3 and self.eph.alive[self.T]:
            self.view_body(self.T, 40 * self.eph.radius[self.T])
        elif self.state == "flight":
            if k in (pygame.K_s, pygame.K_RETURN, pygame.K_KP_ENTER):
                self.skip_flight()
        elif self.state == "aim":
            if k in (pygame.K_SPACE, pygame.K_RETURN, pygame.K_KP_ENTER):
                self.fire()
            elif k == pygame.K_a:
                self.auto_aim()
            elif k == pygame.K_m:
                self.min_mass()
            elif k == pygame.K_TAB:
                self.next_solution()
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
            self.drag_button = ev.button
        elif ev.type == pygame.MOUSEMOTION and self.drag_start is not None:
            if not self.dragging:
                dx, dy = ev.pos[0] - self.drag_start[0], ev.pos[1] - self.drag_start[1]
                self.dragging = dx * dx + dy * dy > 25
            if self.dragging:
                cam.pan(*ev.rel)
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button in (1, 2, 3) and self.drag_start is not None:
            if not self.dragging and ev.button == 1 and self.state == "aim":
                w = cam.to_world(*ev.pos)
                pe = self.eph.positions(self.t_launch)[EARTH]
                self._set_world_angle(math.atan2(w[1] - pe[1], w[0] - pe[0]))
            self.drag_start = None
            self.dragging = False

    # ----------------------------------------------------------- update

    def update(self, dt):
        self.cam.update(dt, 4.0 if self.state == "flight" else 6.0)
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
        elif self.state == "result":
            self.world_t += 1.5 * DAY * dt if self.T != MOON else 0.2 * DAY * dt
        for d in self.debris:
            d.advance_to(self.world_t)

    def _aim_update(self, dt):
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
        # Waiting: time runs while W (or the WAIT button) is held, faster and faster.
        if keys[pygame.K_w] or self.btn_wait.pressed:
            self.wait_time += dt
            rate = min(400.0, 6.0 * 2 ** (self.wait_time / 0.5)) * DAY
            self._set_date(self.t_launch + rate * dt)
        else:
            self.wait_time = 0.0
        self.world_t = self.t_launch
        # Background computing, a slice per frame.
        if self.planner is not None:
            self.planner.advance(PLANNER_BUDGET)
            if self.planner.done:
                pl = self.planner
                self.planner = None
                self.planner_note = pl.message
                if pl.solutions:
                    self.solutions = pl.solutions
                    self.sol_index = min(pl.solution_index, len(self.solutions) - 1)
                if pl.alternatives and len(pl.solutions) <= 1 and not self.planner_note:
                    self.planner_note = "No other route reaches it at this speed and date."
                if pl.prediction is not None and pl.prediction.done and (pl.success or pl.prediction.kind == "hit"):
                    self.angle, self.speed, self.mass = pl.params.angle, pl.params.speed, pl.params.mass
                    self.speed_slider.value, self.mass_slider.value = self.speed, self.mass
                    self.pred = pl.prediction
                    self.stale = None
                    self.app.sounds.play("click")
                elif not pl.success:
                    self.app.sounds.play("fail")
        elif self.pred is None:
            if time.monotonic() - self.dirty_at > 0.12 or self.fire_pending:
                self.pred = Prediction(self.eph, self.T, self._params(), self.level.horizon)
        if self.pred is not None and not self.pred.done and self.planner is None:
            self.pred.advance(COMPUTE_BUDGET)
        if self.fire_pending and self.pred is not None and self.pred.done:
            self._start_flight()

    # ----------------------------------------------------------- drawing

    def draw(self, surf):
        ui = self.app.ui
        eph = self.eph
        scr = self.app.world.draw(surf, self.cam, eph, self.world_t, target=self.T)
        clip = surf.get_clip()
        surf.set_clip(self.cam.rect)
        for d in self.debris:
            pts = self.cam.to_screen(d.r)
            col = lerp_color(BG, d.color, 0.9)
            w, h = surf.get_size()
            for (x, y), s in zip(pts, d.size):
                if -5 < x < w + 5 and -5 < y < h + 5:
                    pygame.draw.circle(surf, col, (int(x), int(y)), max(1, int(s * ui.scale)))
        if self.state == "aim":
            self._draw_aim_layer(surf, scr)
        elif self.state in ("flight", "outcome"):
            self._draw_flight_layer(surf)
        for ex, anchor in self.effects:
            a = self.cam.to_screen(anchor())
            ex.draw(surf, a)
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

    def _draw_path(self, surf, pred: Prediction, upto: Optional[float] = None, dim: bool = False):
        ts, rs, vs = pred.path()
        if len(ts) < 2:
            return
        if upto is not None:
            k = int(np.searchsorted(ts, upto))
            ts, rs = ts[:k], rs[:k]
            if len(ts) < 1:
                return
            ts = np.append(ts, upto)
            rs = np.vstack([rs, pred.position(upto)])
        pts = self.cam.to_screen(rs)
        n = len(pts)
        chunk = max(2, n // 24)
        for i in range(0, n - 1, chunk - 1):
            seg = pts[i:i + chunk]
            f = i / max(1, n - 1)
            col = lerp_color(TRAJ_A, TRAJ_B, f)
            if dim:
                col = lerp_color(BG, col, 0.35)
            draw_polyline(surf, seg, col, 2 if not dim else 1)
        # Time ticks.
        span = ts[-1] - ts[0]
        if span > 0 and not dim:
            step = next((s for s in (1 / 24, 0.25, 1, 5, 10, 30, 100, 365, 3650)
                         if span / (s * DAY) <= 16), 36500) * DAY
            tick_t = np.arange(ts[0] + step, ts[-1], step)
            for tt in tick_t[:20]:
                p = self.cam.to_screen(pred.position(tt))
                pygame.draw.circle(surf, (210, 220, 240), (int(p[0]), int(p[1])), self.app.ui.px(2))

    def _draw_aim_layer(self, surf, scr):
        ui, eph = self.app.ui, self.eph
        if self.stale is not None:
            self._draw_path(surf, self.stale, dim=True)
        pred = self.pred
        if pred is not None:
            self._draw_path(surf, pred, dim=not pred.done)
            if pred.done:
                self._draw_encounter(surf, pred)
                self._draw_preview_runner(surf, pred)
        # Aim arrow from Earth.
        e = scr[EARTH]
        a = self.angle + prograde_angle(eph, self.t_launch)
        L = ui.px(46)
        tip = (e[0] + L * math.cos(a), e[1] - L * math.sin(a))
        pygame.draw.line(surf, ACCENT, (int(e[0]), int(e[1])), (int(tip[0]), int(tip[1])), ui.px(2))
        for da in (2.6, -2.6):
            q = (tip[0] + ui.px(9) * math.cos(a + da), tip[1] - ui.px(9) * math.sin(a + da))
            pygame.draw.line(surf, ACCENT, (int(tip[0]), int(tip[1])), (int(q[0]), int(q[1])), ui.px(2))

    def _draw_preview_runner(self, surf, pred: Prediction):
        """A marker that flies the predicted path on a loop, with the target
        moving in step - you can watch the interception before you fire."""
        ui, eph = self.app.ui, self.eph
        ts, _, _ = pred.path()
        t0, t1 = float(ts[0]), float(pred.t_play_end)
        if t1 <= t0 or len(ts) < 2:
            return
        phase = (time.monotonic() % 3.2) / 3.2
        s = phase ** 0.8                         # linger a little near the end
        t = t0 + (t1 - t0) * s
        p = self.cam.to_screen(pred.position(t))
        fade = min(1.0, (1.0 - phase) * 8.0, phase * 20.0)
        col = lerp_color(BG, (255, 255, 255), fade)
        pygame.draw.circle(surf, col, (int(p[0]), int(p[1])), ui.px(3))
        if eph.alive[self.T]:
            g = self.cam.to_screen(eph.positions(t)[self.T])
            r = int(body_px(ui, self.T, eph.radius[self.T], self.cam.scale)) + ui.px(3)
            pygame.draw.circle(surf, lerp_color(BG, BODIES[self.T].color, 0.7 * fade),
                               (int(g[0]), int(g[1])), r, 1)

    def _draw_encounter(self, surf, pred: Prediction):
        ui, eph = self.app.ui, self.eph
        if pred.kind == "hit" or (pred.kind == "other" and pred.hit_body > 0):
            b = pred.hit_body
            t_e = pred.t_hit
        elif math.isfinite(pred.t_closest) and eph.alive[self.T]:
            b, t_e = self.T, pred.t_closest
        else:
            return
        # Path of the body from now to the encounter, then its "ghost" there.
        ts = np.linspace(self.t_launch, t_e, 80)
        path = self.cam.to_screen(eph.positions(ts)[:, b])
        col = lerp_color(BG, BODIES[b].color, 0.6)
        for i in range(0, len(path) - 1, 2):
            pygame.draw.line(surf, col, path[i].astype(int).tolist(), path[i + 1].astype(int).tolist(), 1)
        g = self.cam.to_screen(eph.positions(t_e)[b])
        r = int(body_px(ui, b, eph.radius[b], self.cam.scale)) + ui.px(4)
        pygame.draw.circle(surf, BODIES[b].color, (int(g[0]), int(g[1])), r, 1)
        sp = self.cam.to_screen(pred.position(t_e))
        if pred.kind == "hit":
            label, color = f"IMPACT  {fmt_span(t_e - pred.params.t0)}", GOOD if pred.energy >= pred.U else WARN
        elif pred.kind == "other":
            label, color = f"hits {BODIES[b].name}", WARN
        else:
            label, color = f"miss by {fmt_dist(pred.closest)}", WARN
        pygame.draw.circle(surf, color, (int(sp[0]), int(sp[1])), ui.px(4))
        ui.blit(surf, label, (g[0] + r + ui.px(6), g[1] + ui.px(4)), "small", color, True)

    def _draw_flight_layer(self, surf):
        ui = self.app.ui
        pred = self.flight_pred
        t = self.flight_t if self.state == "flight" else min(self.world_t, pred.t_play_end)
        self._draw_path(surf, pred, dim=True)
        self._draw_path(surf, pred, upto=min(t, pred.t_play_end))
        if self.state == "flight" or (self.state == "outcome" and pred.kind not in ("hit", "other")):
            p = self.cam.to_screen(pred.position(min(t, pred.t_play_end)))
            x, y = int(p[0]), int(p[1])
            pygame.draw.circle(surf, (255, 255, 255), (x, y), ui.px(4))
            pygame.draw.circle(surf, TRAJ_B, (x, y), ui.px(8), 1)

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
            c = (x - k * ui.px(18), bar.centery)
            pygame.draw.circle(surf, ACCENT if filled else (50, 58, 90), c, ui.px(6), 0 if filled else 1)
        ui.blit(surf, "SHOTS", (x - SHOTS_PER_LEVEL * ui.px(18) - ui.px(6), bar.centery), "small", DIM,
                anchor="midright")

    def _section(self, surf, y, title):
        ui = self.app.ui
        x = self.panel.x + ui.px(16)
        ui.blit(surf, title, (x, y), "tiny", FAINT, True)
        img = ui.text(title, "tiny", FAINT, True)
        pygame.draw.line(surf, (40, 48, 80), (x + img.get_width() + ui.px(8), y + img.get_height() // 2),
                         (self.panel.right - ui.px(16), y + img.get_height() // 2))

    def _draw_panel(self, surf):
        ui, eph, T = self.app.ui, self.eph, self.T
        ui.panel(surf, self.panel)
        x = self.panel.x + ui.px(16)
        right = self.panel.right - ui.px(16)
        # ---- target
        self._section(surf, self.y_target, "TARGET")
        b = BODIES[T]
        y = self.y_target + ui.px(18)
        pygame.draw.circle(surf, b.color, (x + ui.px(10), y + ui.px(12)), ui.px(9))
        ui.blit(surf, b.name, (x + ui.px(28), y + ui.px(2)), "h2", TEXT, True)
        if eph.alive[T]:
            M, R = eph.mass[T], eph.radius[T]
            P = eph.positions(self.t_launch)
            if self.compact:
                ui.blit(surf, f"breaks at {binding_energy(M, R):.3g} J", (right, y + ui.px(5)),
                        "small", GOLD, anchor="topright")
            else:
                ui.blit(surf, f"{fmt_dist(float(np.hypot(*(P[T] - P[EARTH]))))} away", (right, y + ui.px(5)),
                        "small", DIM, anchor="topright")
                ui.blit(surf, f"mass {M:.3g} kg   radius {R / 1e3:,.0f} km", (x, y + ui.px(30)), "small", DIM)
                ui.blit(surf, f"breaks at {binding_energy(M, R):.3g} J", (x, y + ui.px(48)), "small", GOLD)
        # ---- shot
        self._section(surf, self.y_shot, "YOUR SHOT")
        vesc = self.escape_speed()
        ui.blit(surf, "Launch speed", (x, self.y_speed), "body", TEXT)
        ui.blit(surf, f"{self.speed / 1e3:,.2f} km/s", (right, self.y_speed), "body",
                BAD if self.speed < vesc else ACCENT, True, "topright")
        self.speed_slider.draw(surf, ui, BAD if self.speed < vesc else ACCENT)
        ui.blit(surf, f"escape speed for this mass {vesc / 1e3:.1f} km/s", (x, self.speed_slider.rect.bottom + ui.px(3)),
                "tiny", BAD if self.speed < vesc else FAINT)
        ui.blit(surf, "Mass", (x, self.y_mass), "body", TEXT)
        ui.blit(surf, fmt_mass(self.mass), (right, self.y_mass), "body", ACCENT, True, "topright")
        self.mass_slider.draw(surf, ui)
        ui.blit(surf, f"slug {2 * slug_radius(self.mass) / 1e3:,.1f} km across", (x, self.mass_slider.rect.bottom + ui.px(3)),
                "tiny", FAINT)
        ui.blit(surf, "Direction", (x, self.y_dir), "body", TEXT)
        pro = prograde_angle(eph, self.t_launch)
        P = eph.positions(self.t_launch)
        sun_a = math.atan2(P[SUN, 1] - P[EARTH, 1], P[SUN, 0] - P[EARTH, 0])
        self.dial.draw(surf, ui, self.angle + pro, pro, sun_a)
        tx = self.dial.rect.right + ui.px(46)
        ty = self.dial.rect.centery - ui.px(36)
        ui.blit(surf, f"{math.degrees(self.angle):+.3f} deg", (tx, ty), "h2", ACCENT, True)
        ui.blit(surf, "from prograde", (tx, ty + ui.px(24)), "small", DIM)
        ui.blit(surf, "drag the dial, click the map,", (tx, ty + ui.px(46)), "tiny", FAINT)
        ui.blit(surf, "or Left/Right (+Shift, +Ctrl)", (tx, ty + ui.px(60)), "tiny", FAINT)
        ui.blit(surf, "Launch date", (x, self.y_date), "body", TEXT)
        waited = (self.t_launch - self.t_min) / DAY
        ui.blit(surf, fmt_date(self.t_launch) + (f"  (+{waited:,.0f} d)" if waited >= 0.5 else ""),
                (self.btn_now.rect.x - ui.px(8), self.y_date), "body", ACCENT, True, "topright")
        for btn in self.btn_date + [self.btn_wait, self.btn_now]:
            btn.enabled = True
        self.btn_now.enabled = waited > 0.01
        for btn in self.btn_date + [self.btn_wait, self.btn_now]:
            btn.draw(surf, ui)
        # ---- targeting computer
        self._section(surf, self.y_comp, "TARGETING COMPUTER")
        busy = self.planner is not None
        self.btn_auto.enabled = not busy and eph.alive[T]
        has_hit = self.pred is not None and self.pred.done and self.pred.kind == "hit"
        self.btn_minmass.enabled = not busy and has_hit
        self.btn_auto.draw(surf, ui)
        self.btn_minmass.draw(surf, ui)
        ys = self.y_comp_status
        self.btn_next.visible = not busy and len(self.solutions) >= 1
        if busy:
            pl = self.planner
            bar = pygame.Rect(x, ys + ui.px(4), right - x, ui.px(6))
            pygame.draw.rect(surf, (36, 44, 74), bar, border_radius=ui.px(3))
            fill = bar.copy()
            fill.w = max(ui.px(6), int(bar.w * pl.progress))
            pygame.draw.rect(surf, ACCENT, fill, border_radius=ui.px(3))
            ui.blit(surf, pl.status + "  (Esc cancels)", (x, ys + ui.px(14)), "tiny", DIM)
        else:
            if self.solutions:
                ui.blit(surf, f"route {self.sol_index + 1} of {len(self.solutions)}", (x, ys + ui.px(3)),
                        "small", DIM)
            elif self.planner_note:
                for k, line in enumerate(ui.wrap(self.planner_note, "tiny", right - x)[:2]):
                    ui.blit(surf, line, (x, ys + k * ui.px(14)), "tiny", WARN)
            self.btn_next.draw(surf, ui)
        # ---- prediction
        self._section(surf, self.y_pred, "PREDICTION")
        self._draw_prediction(surf, x, right, self.y_pred + ui.px(20))
        # ---- fire
        self.btn_fire.enabled = not busy and self.state == "aim" and eph.alive[T]
        self.btn_fire.label = "COMPUTING..." if self.fire_pending else "FIRE"
        self.btn_fire.draw(surf, ui)

    def _draw_prediction(self, surf, x, right, y):
        ui, eph = self.app.ui, self.eph
        pred = self.pred
        lh = ui.px(20)
        if pred is None or not pred.done:
            prog = pred.progress if pred is not None else 0.0
            ui.blit(surf, f"Computing trajectory... {prog:.0%}", (x, y), "body", DIM)
            return
        P0 = pred.params
        if pred.kind == "hit":
            ok = pred.energy >= pred.U
            ui.blit(surf, f"IMPACT after {fmt_span(pred.t_hit - P0.t0)}", (x, y), "body", GOOD, True)
            ui.blit(surf, f"at {pred.v_imp / 1e3:,.2f} km/s", (right, y), "body", TEXT, anchor="topright")
            y += lh + ui.px(4)
            frac = pred.energy / pred.U
            bar = pygame.Rect(x, y + ui.px(4), right - x, ui.px(8))
            pygame.draw.rect(surf, (36, 44, 74), bar, border_radius=ui.px(4))
            fill = bar.copy()
            fill.w = max(ui.px(4), int(bar.w * min(1.0, frac / 2)))
            pygame.draw.rect(surf, GOOD if ok else BAD, fill, border_radius=ui.px(4))
            mid = bar.x + bar.w // 2
            pygame.draw.line(surf, TEXT, (mid, bar.y - ui.px(3)), (mid, bar.bottom + ui.px(3)), 1)
            y += ui.px(16)
            ui.blit(surf, f"impact energy {frac:.0%} of what breaks it", (x, y), "small",
                    GOOD if ok else BAD)
            y += lh
            score = shot_score(pred.U, P0.mass, P0.speed)
            if ok:
                lv = self.level
                ui.blit(surf, f"Destroys it: {score:,} points", (x, y), "body", GOLD, True)
                draw_stars(surf, ui, (right - ui.px(30), y + ui.px(10)), stars_for(lv, score), 7)
            else:
                ui.blit(surf, "Not enough energy: heavier or faster (or M)", (x, y), "small", WARN)
        elif pred.kind == "other":
            name = BODIES[pred.hit_body].name
            msg = {SUN: "Plunges into the Sun", EARTH: "Falls back to Earth"}.get(pred.hit_body, f"Hits {name}")
            ui.blit(surf, msg, (x, y), "body", WARN, True)
            if pred.hit_body == EARTH:
                ui.blit(surf, "Launch faster than the escape speed.", (x, y + lh), "small", DIM)
        elif pred.kind == "escaped":
            ui.blit(surf, "Leaves the solar system", (x, y), "body", WARN, True)
        else:
            ui.blit(surf, f"MISS by {fmt_dist(pred.closest)}", (x, y), "body", WARN, True)
            if math.isfinite(pred.t_closest):
                ui.blit(surf, f"closest after {fmt_span(pred.t_closest - P0.t0)}", (x, y + lh), "small", DIM)
            ui.blit(surf, "Press A to let the computer aim.", (x, y + 2 * lh), "small", DIM)

    def _draw_flight_panel(self, surf):
        ui = self.app.ui
        pred = self.flight_pred
        ui.panel(surf, self.panel)
        x = self.panel.x + ui.px(16)
        right = self.panel.right - ui.px(16)
        y = self.panel.y + ui.px(16)
        self._section(surf, y, f"SHOT {self.shots_fired}")
        y += ui.px(24)
        t = self.flight_t if self.state == "flight" else pred.t_play_end
        rows = [("Flight time", fmt_span(t - pred.params.t0)),
                ("Mass", fmt_mass(pred.params.mass)),
                ("Launch speed", f"{pred.params.speed / 1e3:,.2f} km/s")]
        p = pred.position(min(t, pred.t_play_end))
        ts, rs, vs = pred.path()
        i = min(len(ts) - 1, max(0, int(np.searchsorted(ts, t))))
        v = vs[i]
        P, V = self.eph.state(min(t, pred.t_play_end))
        rows.append(("Speed vs Sun", f"{float(np.hypot(*v)) / 1e3:,.2f} km/s"))
        rows.append(("Distance from Sun", fmt_dist(float(np.hypot(*p)))))
        if self.eph.alive[self.T]:
            rows.append((f"To {BODIES[self.T].name}", fmt_dist(float(np.hypot(*(p - P[self.T]))))))
            rows.append((f"Speed vs {BODIES[self.T].name}", f"{float(np.hypot(*(v - V[self.T]))) / 1e3:,.2f} km/s"))
        for label, val in rows:
            ui.blit(surf, label, (x, y), "body", DIM)
            ui.blit(surf, val, (right, y), "body", TEXT, True, "topright")
            y += ui.px(24)
        y += ui.px(10)
        if self.state == "flight":
            ui.blit(surf, "hold Space to speed up,  S to skip", (x, y), "small", FAINT)

    def _draw_map_hud(self, surf):
        ui = self.app.ui
        r = self.cam.rect
        if self.state == "aim":
            hint = "wheel zoom  -  drag pan  -  click to aim  -  1 / 2 / 3 views  -  A auto-aim  -  Space fire"
            ui.blit(surf, hint, (r.x + ui.px(14), r.bottom - ui.px(14)), "tiny", FAINT, anchor="bottomleft")
        # Scale bar.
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
        ui.blit(surf, f"{nice:g} {unit}", (x2 - px / 2, y - ui.px(6)), "tiny", DIM, anchor="midbottom")

    def _draw_result(self, surf):
        ui = self.app.ui
        r = surf.get_rect()
        ui.veil(surf, (4, 6, 14, 150))
        box = pygame.Rect(0, 0, ui.px(560), ui.px(400))
        box.center = (r.centerx, r.centery + ui.px(20))
        ui.panel(surf, box, PANEL, 245, GOLD if self.result["win"] else PANEL_EDGE)
        name = BODIES[self.T].name.upper()
        y = box.y + ui.px(28)
        res = self.result
        if res["win"]:
            title = f"{name} {'EJECTED' if res['ejected'] else 'DESTROYED'}"
            ui.blit(surf, title, (box.centerx, y), "h1", GOLD, True, "midtop")
            y += ui.px(46)
            draw_stars(surf, ui, (box.centerx, y + ui.px(16)), res["stars"], 16)
            y += ui.px(46)
            ui.blit(surf, f"{res['score']:,} points", (box.centerx, y), "big", TEXT, True, "midtop")
            y += ui.px(54)
            if res["new_best"]:
                ui.blit(surf, "NEW BEST", (box.centerx, y - ui.px(8)), "small", GOOD, True, "midtop")
                y += ui.px(14)
            rows = [(f"Shot {res['shot']}", f"{fmt_mass(res['mass'])}"),
                    ("Launch speed", f"{res['speed'] / 1e3:,.2f} km/s   (energy {0.5 * res['mass'] * res['speed'] ** 2:.3g} J)"),
                    ("Impact", f"{res['v_imp'] / 1e3:,.2f} km/s after {fmt_span(res['flight'])}"),
                    ("Impact energy", f"{res['E']:.3g} J  vs  {res['U']:.3g} J to break")]
            for a, b in rows:
                ui.blit(surf, a, (box.x + ui.px(36), y), "small", DIM)
                ui.blit(surf, b, (box.right - ui.px(36), y), "small", TEXT, anchor="topright")
                y += ui.px(20)
            lv = self.level
            nxt = lv.stars[0] if res["stars"] < 2 else lv.stars[1] if res["stars"] < 3 else None
            if nxt:
                ui.blit(surf, f"{nxt:,} points for the next star: lighter or slower shots score more.",
                        (box.centerx, y + ui.px(8)), "tiny", FAINT, anchor="midtop")
        else:
            ui.blit(surf, "OUT OF SHOTS", (box.centerx, y), "h1", BAD, True, "midtop")
            y += ui.px(60)
            for line in ui.wrap(f"{BODIES[self.T].name} survives. Try AUTO-AIM, a faster launch, or "
                                "wait for a better alignment.", "body", box.w - ui.px(80)):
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


HELP_TEXT = [
    ("GOAL", [
        "Destroy the target with one of your three shots. A planet breaks when the",
        "impact energy (1/2 x reduced mass x relative speed^2) beats its binding",
        "energy 3GM^2/5R. Otherwise it swallows the shot and gets heavier.",
    ]),
    ("SCORE", [
        "score = 1000 x (binding energy / your launch energy)^(1/3).",
        "Lighter and slower shots score more - so let physics add the energy:",
        "fall toward the Sun, meet planets head-on, use their gravity, and",
        "wait for good alignments.",
    ]),
    ("AIMING", [
        "Speed and mass: sliders, Up/Down and PgUp/PgDn (Shift = fine).",
        "Direction: drag the dial, click the map, or Left/Right",
        "    (Shift 0.1 deg, Ctrl 0.01 deg, both 0.001 deg).",
        "Date: buttons, [ and ] (Shift = 30 days), hold W to wait.",
        "A: auto-aim (direction + smallest mass that breaks it).",
        "M: smallest mass for the current path.   Tab: other routes.",
        "Space: fire.   During flight: hold Space to speed up, S to skip.",
    ]),
    ("VIEW", [
        "Mouse wheel zooms at the cursor, drag to pan.",
        "1 overview, 2 Earth, 3 target.   F11 fullscreen.   Esc menu.",
    ]),
    ("PHYSICS", [
        "Planets follow JPL orbital elements from 1 Nov 2026. Your shot flies",
        "through the gravity of the Sun, every planet, the Moon and Pluto",
        "(adaptive Runge-Kutta). Heavy slugs are pulled harder by everything",
        "they pass, Earth included: they need more speed to escape.",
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
        check(f"Auto-aim breaks {name}", ok, detail)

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
