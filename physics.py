"""Physics: constants, the planets' orbits (JPL elements + Kepler's equation),
the shot integrator, hit rules, the (hidden) aim solver, debris and runaways.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np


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
MIN_SHOT_DAMAGE = 0.05          # FIRE auto-sizes the shot so a hit on the target deals
                                # at least this share of its binding energy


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


WIN_POINTS = 1000               # every win is worth this, however clumsy
EFFICIENCY_POINTS = 1000        # ... plus up to about this for a light, economical shot
EFFICIENCY_EXPONENT = 0.2       # gentle: 10x the energy only costs ~37% of the bonus
SPARE_SHOT_POINTS = 150         # ... plus this for every shot you did not need


def efficiency_points(U: float, energy_spent: float) -> int:
    """The bonus for economy: EFFICIENCY_POINTS x (U / energy)^0.2."""
    return int(round(EFFICIENCY_POINTS * (U / max(energy_spent, 1.0)) ** EFFICIENCY_EXPONENT))


def shot_score(U: float, mass: float, speed: float) -> int:
    """Points for destroying a body of binding energy U with one shot.

    Launch speeds below SCORE_MIN_SPEED count as SCORE_MIN_SPEED, so a shot
    that is merely dropped does not score infinitely.
    """
    e_launch = 0.5 * max(mass, 1.0) * max(speed, SCORE_MIN_SPEED) ** 2
    return WIN_POINTS + efficiency_points(U, e_launch)


def level_score(U: float, energy_spent: float) -> int:
    """Points for a win (before spare shots and tricks): WIN_POINTS plus the
    efficiency bonus.  Clean misses cost nothing; softening-up hits count
    half (see levels.MISS_ENERGY_SHARE / HIT_ENERGY_SHARE)."""
    return WIN_POINTS + efficiency_points(U, energy_spent)


def collision_energy(m: float, M: float, v_rel: float) -> float:
    """Kinetic energy in the centre-of-mass frame, 1/2 (m M / (m + M)) v^2 [J]."""
    return 0.5 * (m * M / (m + M)) * v_rel * v_rel


def mass_for_energy(M: float, energy: float, v_rel: float) -> Optional[float]:
    """Shot mass whose collision energy with a body of mass M at relative
    speed v is `energy`.

    Solves 1/2 (m M/(m+M)) v^2 = E  ->  m = k M / (M - k) with k = 2 E / v^2.
    None if even an infinite mass would not do (the arrival is too slow).
    """
    if v_rel <= 0:
        return None
    k = 2.0 * energy / (v_rel * v_rel)
    if k >= 0.999 * M:
        return None
    return k * M / (M - k)


def required_mass(M: float, R: float, v_rel: float, margin: float = 0.015) -> Optional[float]:
    """Smallest shot mass whose collision energy beats U(M, R) at relative speed v."""
    return mass_for_energy(M, binding_energy(M, R) * (1.0 + margin), v_rel)


def calibrated_mass(M: float, R: float, v_rel: float, damage: float,
                    graze_factor: float = 1.0, margin: float = 0.08) -> Optional[float]:
    """Shot mass that deals `damage` (a share of the body's binding energy)
    when it arrives at v_rel.  A graze only deals graze_factor of its energy,
    so it needs that much more.  None if no mass can do it at this speed."""
    if damage > graze_factor:
        return None
    energy = damage * (1.0 + margin) * binding_energy(M, R) / max(graze_factor, 1e-6)
    return mass_for_energy(M, energy, v_rel)


def shot_damage(energy: float, U: float, zone: str, graze_factor: float) -> float:
    """Share of a body's binding energy a hit takes off its integrity: all of
    it dead-on or in the bullseye, graze_factor of it (capped) further out."""
    dmg = energy / max(U, 1.0)
    return dmg if zone in ("direct", "bullseye") else min(dmg, 1.0) * graze_factor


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


# =============================================================================
# Obstacles (endless mode): gravity that acts on the shot and nothing else
# =============================================================================

@dataclass(frozen=True)
class Obstacle:
    """A point of gravity that bends the shot but leaves the planets alone.

    Its place is given in the TARGET's frame, which turns with the target:
    x points from the target's parent (the Sun; Earth for the Moon) out
    through the target, y along its orbit.  So "x < 0" is the side shots
    from the inner solar system arrive from, wherever the target has moved.
    An obstacle can circle a point of that frame (radius, omega).
    """
    kind: str                  # well | repulsor | sentinel | twin | mine
    cx: float                  # centre in the target's frame [m]
    cy: float
    gm: float                  # G x mass [m^3/s^2]; negative pushes the shot away
    core: float = 0.0          # a shot touching this radius is swallowed (0: none)
    soft: float = 0.0          # softening length: the pull stays finite near the centre
    radius: float = 0.0        # circles (cx, cy) at this radius ...
    omega: float = 0.0         # ... at this angular speed [rad/s]
    phase: float = 0.0


OBSTACLE_INFO = {
    "well": ("DARK STAR", "Pulls your shot in. Slingshot round it - touch the core and the shot is gone."),
    "repulsor": ("REPULSOR", "Anti-gravity. Pushes your shot away: thread past it or use it to bounce."),
    "sentinel": ("SENTINEL", "A dark star circling the target. Time your arrival."),
    "twin": ("TWIN STARS", "Two dark stars whirling round each other. The gap between them moves."),
    "mine": ("GRAVITY MINE", "Weak pull, deadly to touch. They come in fields."),
}
OBSTACLE_SHORT = {
    "well": "pulls; its core swallows",
    "repulsor": "pushes your shot away",
    "sentinel": "dark star circling the target",
    "twin": "two dark stars spinning",
    "mine": "weak pull, deadly core",
}


class ObstacleField:
    """All the obstacles of one endless sector, anchored to the target."""

    def __init__(self, target: int, items: List[Obstacle], t0: float, v_ref: float = 0.0,
                 h_ref: float = 0.0):
        self.target = target
        # The arrival speed and hitbox size the strengths were set from (for
        # showing how hard each one bends a passing shot; 0 if unknown).
        self.v_ref, self.h_ref = float(v_ref), float(h_ref)
        self.parent = max(0, BODIES[target].parent)
        self.items = list(items)
        self.t0 = float(t0)
        a = lambda name: np.array([getattr(o, name) for o in self.items], dtype=float)
        self.cx, self.cy, self.gm = a("cx"), a("cy"), a("gm")
        self.core, self.soft2 = a("core"), a("soft") ** 2
        self.rad, self.omega, self.phase = a("radius"), a("omega"), a("phase")
        self.core2 = np.where(self.core > 0, self.core ** 2, -1.0)
        self.has_core = bool((self.core > 0).any())
        self.n = len(self.items)

    def local(self, t: float) -> np.ndarray:
        """Positions in the target's frame at time t, (n, 2)."""
        ang = self.phase + self.omega * (t - self.t0)
        return np.stack([self.cx + self.rad * np.cos(ang), self.cy + self.rad * np.sin(ang)], axis=1)

    def positions(self, P, t: float) -> np.ndarray:
        """World positions, given every body's position P at time t."""
        rel = P[self.target] - P[self.parent]
        n = math.hypot(float(rel[0]), float(rel[1])) or 1.0
        ux, uy = rel[0] / n, rel[1] / n
        L = self.local(t)
        return P[self.target][None, :] + np.stack([L[:, 0] * ux - L[:, 1] * uy,
                                                   L[:, 0] * uy + L[:, 1] * ux], axis=1)

    def positions_many(self, P_all, ts) -> np.ndarray:
        """World positions at many times: P_all (n, N_BODIES, 2) -> (n, m, 2)."""
        ts = np.asarray(ts, dtype=float)
        rel = P_all[:, self.target] - P_all[:, self.parent]
        nrm = np.hypot(rel[:, 0], rel[:, 1])
        nrm[nrm == 0] = 1.0
        ux, uy = (rel[:, 0] / nrm)[:, None], (rel[:, 1] / nrm)[:, None]
        ang = self.phase[None] + self.omega[None] * (ts[:, None] - self.t0)
        lx = self.cx[None] + self.rad[None] * np.cos(ang)
        ly = self.cy[None] + self.rad[None] * np.sin(ang)
        base = P_all[:, self.target]
        return np.stack([base[:, 0, None] + lx * ux - ly * uy, base[:, 1, None] + lx * uy + ly * ux], axis=-1)

    def speeds(self) -> np.ndarray:
        """How fast each one moves in the target's frame [m/s]."""
        return np.abs(self.omega) * self.rad

    def accel(self, O: np.ndarray, r: np.ndarray) -> np.ndarray:
        """Pull of every obstacle (at O) on shots at r, (K, 2)."""
        d = O[None, :, :] - r[:, None, :]
        r2 = np.einsum("knj,knj->kn", d, d) + self.soft2[None]
        w = self.gm / (r2 * np.sqrt(r2))
        return np.einsum("kn,knj->kj", w, d)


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
        obs = getattr(eph, "obstacles", None)
        self.obs: Optional[ObstacleField] = obs if obs is not None and obs.n and alive[obs.target] else None
        self.hit_obstacle = np.full(K, -1)            # which obstacle swallowed it
        self.P, self.V = self.tab.state(self.t)
        self.acc = self._accel(self.P, self.r, self.t)
        self.h = 20.0
        self.hit_body = np.full(K, -1)
        self.hit_t = np.full(K, np.nan)
        self.hit_pos = np.full((K, 2), np.nan)
        self.hit_vrel = np.full((K, 2), np.nan)       # shot velocity relative to the body
        self.end_reason = np.zeros(K, dtype=int)      # 0 flying, 1 hit, 2 time up, 3 escaped,
                                                      # 4 swallowed by an obstacle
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

    def _accel(self, P, r, t):
        d = P[None, :, :] - r[:, None, :]
        r2 = np.einsum("knj,knj->kn", d, d)
        w = self.mu / (r2 * np.sqrt(r2))
        a = np.einsum("kn,knj->kj", w, d)
        if self.obs is not None:
            a = a + self.obs.accel(self.obs.positions(P, t), r)
        return a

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
        obs = self.obs
        if obs is not None:
            # Obstacles ride with the target: close them in steps too.
            O0 = obs.positions(P0, t)
            do0 = O0[None] - r[:, None]
            dist_o = np.sqrt(np.einsum("knj,knj->kn", do0, do0) + obs.soft2[None])
            v_o = np.hypot(*(V0[obs.target][None] - v).T)[:, None] + obs.speeds()[None]
            h = min(h, float((STEP_ETA * dist_o / np.maximum(v_o, 1e-9)).min()))
        h = max(h, 1e-3)

        # ---- Dormand-Prince stages (second-order system r' = v, v' = a) ----
        for _attempt in range(16):
            kr1, kv1 = v, a1
            r2 = r + h * _A21 * kr1
            v2 = v + h * _A21 * kv1
            kv2 = self._accel(eph.positions(t + _C2 * h), r2, t + _C2 * h)
            r3 = r + h * (_A31 * kr1 + _A32 * v2)
            v3 = v + h * (_A31 * kv1 + _A32 * kv2)
            kv3 = self._accel(eph.positions(t + _C3 * h), r3, t + _C3 * h)
            r4 = r + h * (_A41 * kr1 + _A42 * v2 + _A43 * v3)
            v4 = v + h * (_A41 * kv1 + _A42 * kv2 + _A43 * kv3)
            kv4 = self._accel(eph.positions(t + _C4 * h), r4, t + _C4 * h)
            r5 = r + h * (_A51 * kr1 + _A52 * v2 + _A53 * v3 + _A54 * v4)
            v5 = v + h * (_A51 * kv1 + _A52 * kv2 + _A53 * kv3 + _A54 * kv4)
            kv5 = self._accel(eph.positions(t + _C5 * h), r5, t + _C5 * h)
            P1, V1 = eph.state(t + h)
            r6 = r + h * (_A61 * kr1 + _A62 * v2 + _A63 * v3 + _A64 * v4 + _A65 * v5)
            v6 = v + h * (_A61 * kv1 + _A62 * kv2 + _A63 * kv3 + _A64 * kv4 + _A65 * kv5)
            kv6 = self._accel(P1, r6, t + h)
            rn = r + h * (_B1 * kr1 + _B3 * v3 + _B4 * v4 + _B5 * v5 + _B6 * v6)
            vn = v + h * (_B1 * kv1 + _B3 * kv3 + _B4 * kv4 + _B5 * kv5 + _B6 * kv6)
            kv7 = self._accel(P1, rn, t + h)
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
        # Swallowed by an obstacle's core before reaching anything else?
        swallowed = np.zeros(len(idx), dtype=bool)
        s_end = s_first
        if obs is not None and obs.has_core:
            O1 = obs.positions(P1, t + h)
            dq0 = O0[None] - r[:, None]
            sq = (O1[None] - rn[:, None]) - dq0
            Aq = np.einsum("knj,knj->kn", sq, sq)
            Bq = 2.0 * np.einsum("knj,knj->kn", dq0, sq)
            Cq = np.einsum("knj,knj->kn", dq0, dq0) - obs.core2[None]
            dq = Bq * Bq - 4.0 * Aq * Cq
            with np.errstate(invalid="ignore", divide="ignore"):
                sq_in = (-Bq - np.sqrt(np.maximum(dq, 0.0))) / (2.0 * Aq)
            inside = (obs.core2[None] > 0) & (((dq >= 0) & (sq_in >= 0) & (sq_in <= 1) & (Aq > 0)) | (Cq <= 0))
            s_q = np.where(inside, np.where(Cq <= 0, 0.0, sq_in), np.inf)
            q_first = np.argmin(s_q, axis=1)
            s_qf = s_q[np.arange(len(idx)), q_first]
            swallowed = np.isfinite(s_qf) & (s_qf < s_first)
            if swallowed.any():
                did_hit = did_hit & ~swallowed
                s_end = np.where(swallowed, s_qf, s_first)
        stopped = did_hit | swallowed

        # ---- closest approach to the target ---------------------------------
        T = self.target
        if T >= 0:
            dT, sT = d0[:, T], seg[:, T]
            aa = np.einsum("kj,kj->k", sT, sT)
            with np.errstate(invalid="ignore", divide="ignore"):
                s_c = np.where(aa > 0, -np.einsum("kj,kj->k", dT, sT) / aa, 0.0)
            s_c = np.clip(s_c, 0.0, 1.0)
            s_c = np.where(stopped, np.minimum(s_c, s_end), s_c)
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
            frac = float(s_end[0]) if stopped[0] else 1.0
            dv = np.where(alive[:, None], 0.5 * h * frac * (a0 + a1), 0.0)
            self.dr += h * frac * (self.kick + 0.5 * dv)
            self.kick += dv

        # ---- commit ----------------------------------------------------------
        self.r[idx] = rn
        self.v[idx] = vn
        self.acc[idx] = kv7
        if swallowed.any():
            k = np.flatnonzero(swallowed)
            j = idx[k]
            sw = s_end[k][:, None]
            self.hit_obstacle[j] = q_first[k]
            self.hit_t[j] = t + sw[:, 0] * h
            self.hit_pos[j] = r[k] + sw * (rn[k] - r[k])
            self.end_reason[j] = 4
            self.active[j] = False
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
        gone = (np.hypot(*rn.T) > self.escape_r) & (np.einsum("kj,kj->k", rn, vn) > 0) & ~stopped
        if gone.any():
            self.end_reason[idx[gone]] = 3
            self.active[idx[gone]] = False
        self.t = t + h
        self.P, self.V = P1, V1
        self.steps += 1
        if self.store:
            self.path_dr.append(self.dr.copy())
            self.path_kick.append(self.kick.copy())
            if stopped[0]:
                s = float(s_end[0])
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
        self.obstacle = -1                    # obstacle that swallowed it (kind "swallowed")
        self.swallow_pos = np.full(2, np.nan)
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
        if f.end_reason[0] == 4:              # swallowed by an obstacle's core
            self.kind = "swallowed"
            self.obstacle = int(f.hit_obstacle[0])
            self.t_play_end = float(f.hit_t[0])
            self.swallow_pos = f.hit_pos[0].copy()
            return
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

    @property
    def damage(self) -> float:
        """Share of the struck body's binding energy this shot takes off it."""
        if self.kind not in ("hit", "other") or self.hit_body in (SUN, EARTH):
            return 0.0
        return shot_damage(self.energy, self.U, self.zone, self.graze_factor)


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
        other = ((f.hit_body >= 0) & (f.hit_body != T)) | (f.end_reason == 4)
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


class ShotCalibrator:
    """Sizes a shot the moment it is fired, so a hit on the target always
    does real damage: at least MIN_SHOT_DAMAGE of its binding energy.

    The bar is planet dependent: binding energy grows as M^2 / R, so the
    Moon needs a pebble next to what Jupiter needs, and the arrival speed
    (which the finished Prediction knows) sets the rest.  Only the mass is
    ever RAISED - a shot that already hurts enough is left alone, and a
    shot that misses outright stays a miss (aiming is your job).

    A heavier slug flies a little differently (every body pulls it with
    G (M + m)), so the new mass is checked with a fresh Prediction.  If the
    extra weight bends it off the target, the aim is nudged by a fraction
    of a degree around your own aim to put it back on.  Time-sliced: call
    advance(seconds) until it returns True, then fire `prediction`.
    """

    MAX_ROUNDS = 6
    REAIM_WIDTHS = (math.radians(0.25), math.radians(1.0))

    def __init__(self, eph: Ephemeris, target: int, pred: Prediction, horizon: float,
                 mass_range: Tuple[float, float], min_damage: float = MIN_SHOT_DAMAGE):
        self.eph, self.target, self.horizon = eph, target, horizon
        self.mass_range = mass_range
        self.min_damage = min_damage
        self.original = pred
        self.params = pred.params.copy()
        self.prediction = pred           # what will be fired
        self.best: Optional[Prediction] = None
        self.best_damage = -1.0
        self.rounds = 0
        self.reaims = 0
        self.solver: Optional[AimSolver] = None
        self.pending: Optional[Prediction] = None
        self.done = False
        self.message = ""
        self._judge(pred)

    @property
    def changed(self) -> bool:
        return self.prediction is not self.original

    @property
    def reaimed(self) -> bool:
        return self.prediction.params.angle != self.original.params.angle

    def _hits(self, pred: Prediction) -> bool:
        return pred.kind == "hit" and pred.hit_body == self.target

    def _finish(self, pred: Prediction, message: str = ""):
        self.prediction, self.done, self.message = pred, True, message
        self.pending = self.solver = None

    def _fallback(self, message: str):
        self._finish(self.best if self.best is not None else self.original, message)

    def _predict(self):
        self.solver = None
        self.pending = Prediction(self.eph, self.target, self.params, self.horizon)

    def _reaim(self):
        w = self.REAIM_WIDTHS[min(self.reaims, len(self.REAIM_WIDTHS) - 1)]
        self.reaims += 1
        self.pending = None
        self.solver = AimSolver(self.eph, self.target, self.params.t0, self.params.speed,
                                self.params.mass, self.horizon, center=self.original.params.angle,
                                half_width=w, enough=1, site=self.params.site)

    def _judge(self, pred: Prediction):
        self.rounds += 1
        if not self._hits(pred):
            if pred is self.original:
                self._finish(pred)           # your miss: nothing to size
            elif self.reaims < len(self.REAIM_WIDTHS) and self.rounds <= self.MAX_ROUNDS:
                self._reaim()                # the extra weight bent it away
            else:
                self._fallback("The heavier shot would not stay on target.")
            return
        dmg = pred.damage
        if dmg > self.best_damage:
            self.best, self.best_damage = pred, dmg
        if dmg >= self.min_damage * 0.999:
            self._finish(pred)
            return
        if self.rounds > self.MAX_ROUNDS:
            self._fallback("")
            return
        M, R = self.eph.mass[self.target], self.eph.radius[self.target]
        need = calibrated_mass(M, R, pred.v_imp, self.min_damage,
                               1.0 if pred.zone in ("direct", "bullseye") else pred.graze_factor)
        if need is None:
            self._fallback("Arriving too slowly for any mass to do much damage.")
            return
        need = min(max(need, self.mass_range[0]), self.mass_range[1])
        if need <= self.params.mass * 1.001:
            # The estimate did not climb (a graze that got worse): push 50% harder.
            need = min(self.params.mass * 1.5, self.mass_range[1])
            if need <= self.params.mass * 1.001:
                self._fallback("Even the heaviest shot allowed cannot do more.")
                return
        self.params.mass = need
        self._predict()

    @property
    def progress(self) -> float:
        if self.done:
            return 1.0
        part = self.pending.progress if self.pending is not None else (
            self.solver.progress if self.solver is not None else 0.0)
        return min(0.95, (self.rounds - 1 + part) / self.MAX_ROUNDS)

    def advance(self, budget: float) -> bool:
        deadline = time.perf_counter() + budget
        while not self.done:
            left = deadline - time.perf_counter()
            if left <= 0:
                break
            if self.solver is not None:
                if not self.solver.advance(left):
                    continue
                sols = self.solver.solutions
                if sols:
                    self.params.angle = min(
                        sols, key=lambda x: abs(x.angle - self.original.params.angle)).angle
                    self._predict()
                elif self.reaims < len(self.REAIM_WIDTHS):
                    self._reaim()
                else:
                    self._fallback("The heavier shot would not stay on target.")
                continue
            if not self.pending.advance(left):
                continue
            pred, self.pending = self.pending, None
            self._judge(pred)
        return self.done


# =============================================================================
# Debris: fragments of a destroyed body, on real orbits
# =============================================================================

class Debris:
    """Fragments of a shattered body, moving under the gravity of the Sun and
    every planet and moon still intact.  A chunk that runs into a body is
    absorbed (it stops and is no longer drawn; `impacts` lists the crashes
    for the screen to show).  Leapfrog, so time can run either way: going
    back past a crash brings the chunk back.

    Left out on purpose: the chunks' pull on each other (every pair, far too
    slow and invisible at this scale), and the source planet's own gravity
    (ejecta are given the speed they keep once clear of it).  Encounters
    closer than one time step can resolve are softened, so a chunk grazing
    Jupiter is bent the right way instead of getting a huge spurious kick."""

    def __init__(self, eph: Ephemeris, body: int, t: float, pos, vel, v_spread: float,
                 n: int = 220, seed: int = 7):
        rng = np.random.default_rng(seed)
        ang = rng.uniform(0, 2 * math.pi, n)
        spd = v_spread * rng.uniform(0.25, 1.15, n) ** 1.5
        u = np.stack([np.cos(ang), np.sin(ang)], axis=1)
        self.r = np.asarray(pos, dtype=float) + u * eph.radius[body] * rng.uniform(0.5, 1.5, n)[:, None]
        self.v = np.asarray(vel, dtype=float) + u * spd[:, None]
        self.t = float(t)
        self.t_born = float(t)
        self.parent = BODIES[body].parent
        self.eph = eph
        self.color = BODIES[body].color
        self.size = rng.uniform(0.6, 1.8, n)
        self.born = time.monotonic()          # wall-clock birth, for the white-hot glow
        self.centre_v = np.asarray(vel, dtype=float).copy()
        self._setup(body)

    _serial = 0

    def _setup(self, body: int) -> None:
        Debris._serial += 1
        self.uid = Debris._serial                     # identifies the cloud in the step cache
        self.source = body
        self.dead_at = np.full(len(self.r), np.inf)   # when each chunk crashed (inf: still flying)
        self.impacts: List[Tuple[int, int, np.ndarray]] = []   # (body, chunks, where): new crashes

    @property
    def live(self) -> np.ndarray:
        """Mask of the chunks still flying."""
        return np.isinf(self.dead_at)

    def centre(self) -> np.ndarray:
        """Centre of the chunks still flying (of all of them, if none are)."""
        live = self.live
        return (self.r[live] if live.any() else self.r).mean(axis=0)

    @classmethod
    def ejecta(cls, eph: Ephemeris, body: int, t: float, pos, vel, toward, damage: float,
               seed: int = 7) -> "Debris":
        """Chunks blasted off a planet that survives a hit.

        More damage, more chunks (60 + 260 x damage).  They leave from the hit
        side in a cone around `toward` (back along the shot's path), with some
        spray all round, at 1.05-2.5x the planet's escape speed - so they
        escape.  Their speed is set to what they keep once clear of the
        planet (v_inf^2 = v^2 - v_esc^2), so the planet's own gravity can be
        left out of the integration."""
        rng = np.random.default_rng(seed)
        n = int(60 + 260 * min(1.0, max(0.0, damage)))
        R = eph.radius[body]
        v_esc = math.sqrt(2 * G * eph.mass[body] / R)
        base = math.atan2(toward[1], toward[0]) if np.hypot(*toward) > 0 else 0.0
        cone = rng.random(n) < 0.72
        ang = np.where(cone, base + rng.normal(0, 0.55, n), rng.uniform(0, 2 * math.pi, n))
        v0 = v_esc * rng.uniform(1.05, 2.5, n) ** 1.3
        v_inf = np.sqrt(np.maximum(v0 * v0 - v_esc * v_esc, (0.15 * v_esc) ** 2))
        u = np.stack([np.cos(ang), np.sin(ang)], axis=1)
        d = cls.__new__(cls)
        d.r = np.asarray(pos, dtype=float) + u * R * rng.uniform(1.5, 3.0, n)[:, None]
        d.v = np.asarray(vel, dtype=float) + u * v_inf[:, None]
        d.t = d.t_born = float(t)
        d.parent = BODIES[body].parent
        d.eph = eph
        d.color = BODIES[body].color
        d.size = rng.uniform(0.9, 2.4, n)
        d.born = time.monotonic()
        d.centre_v = np.asarray(vel, dtype=float).copy()
        d._setup(body)
        return d

    FRAME_STEPS = 8                       # most steps one call (one frame) may take
    STEP_MIN, STEP_MAX = 0.01 * DAY, 2.0 * DAY
    STEP_FRACTION = 0.03                  # a step is at most 3% of the strongest pull's time scale
    BLOCK = 8                             # steps between re-choosing the step size
    CACHE_AGE = 30                        # calls before the step size and softening are re-chosen
    _cache: Dict = {}

    def advance_to(self, t: float) -> None:
        Debris.advance_all([self], t)

    @staticmethod
    def advance_all(clouds: List["Debris"], t: float) -> None:
        """Move every cloud toward time t, all chunks integrated together (one
        set of array operations per step however many clouds there are).

        One call takes at most FRAME_STEPS steps, so a frame never stalls.  If
        that is not enough to reach t (a jump of years, e.g. dragging the
        launch date), steps grow as coarse as orbits around the Sun allow
        (planets' pulls are softened); if even that falls short, the clouds stop part-way and catch
        up over the next frames - a brief fast-forward instead of a freeze."""
        clouds = [c for c in clouds if c.t != t]
        if not clouds:
            return
        groups: Dict[float, List[Debris]] = {}
        for c in clouds:
            groups.setdefault(c.t, []).append(c)
        for group in groups.values():
            Debris._advance_group(group, t)

    @staticmethod
    def _advance_group(clouds: List["Debris"], t: float) -> None:
        eph = clouds[0].eph
        tab = eph.table()
        alive = np.flatnonzero(eph.alive)
        mu_all = G * eph.mass[alive]
        # Each cloud ignores its own source's pull (built into the chunks' speed).
        mu_cloud = np.repeat(mu_all[None, :], len(clouds), axis=0)
        for i, c in enumerate(clouds):
            mu_cloud[i, alive == c.source] = 0.0
        R = eph.radius[alive]
        now = clouds[0].t
        forward = t > now
        # Going back in time: chunks that crashed after t fly again, each one
        # from its crash, once the clock passes its crash time.
        waiting: List[Tuple[float, int, int]] = []
        if not forward:
            for i, c in enumerate(clouds):
                for j in np.flatnonzero(np.isfinite(c.dead_at) & (c.dead_at > t)):
                    waiting.append((float(c.dead_at[j]), i, int(j)))
            waiting.sort()                                   # latest crash last
        budget = Debris.FRAME_STEPS
        while now != t and budget > 0:
            while waiting and waiting[-1][0] >= now:
                _, i, j = waiting.pop()
                clouds[i].dead_at[j] = np.inf
            t_block = t if not waiting else max(t, waiting[-1][0])
            idxs = [np.flatnonzero(c.live) for c in clouds]
            owner = np.concatenate([np.full(len(ix), i) for i, ix in enumerate(idxs)])
            if owner.size == 0:
                now = t_block                                # nothing moves until the next revival
                continue
            idx = np.concatenate(idxs)
            r = np.vstack([c.r[ix] for c, ix in zip(clouds, idxs)])
            v = np.vstack([c.v[ix] for c, ix in zip(clouds, idxs)])
            mu = mu_cloud[owner]
            P0 = tab.positions(now)[alive]
            span = t_block - now
            # Frame after frame the same chunks are stepped from where the last
            # call left them: reuse its step size, softening and end-of-step
            # gravity (refreshed every CACHE_AGE calls, or when anything changes).
            key = (tuple(c.uid for c in clouds), eph.version, now, idx.size, forward)
            cache = Debris._cache if Debris._cache.get("key") == key else {}
            if (cache and cache["age"] < Debris.CACHE_AGE
                    and cache["since"] + abs(span) <= 0.1 * cache["tdyn"]):
                step, coarse = cache["step"], cache["coarse"]
                tdyn, since = cache["tdyn"], cache["since"] + abs(span)
            else:
                cache = {}
                # Step: a small fraction of the shortest dynamical time
                # sqrt(d^3 / GM) of any chunk and body: long steps in open space.
                d2 = np.einsum("nbk,nbk->nb", *(2 * [r[:, None, :] - P0[None, :, :]]))
                tdyn2 = float(np.min(d2 * np.sqrt(d2) / np.maximum(mu, 1e-30)))
                tdyn, since = math.sqrt(tdyn2), 0.0
                step = min(max(Debris.STEP_FRACTION * tdyn, Debris.STEP_MIN), Debris.STEP_MAX)
                # Coarse steps (catching up after a big jump) only need to keep the
                # orbits around the Sun stable: planets' pulls are softened.
                sun = int(np.flatnonzero(alive == SUN)[0])
                tsun = math.sqrt(float(np.min(d2[:, sun] * np.sqrt(d2[:, sun]))) / (G * eph.mass[SUN]))
                coarse = max(step, min(0.3 * tsun, 60 * DAY))
            # Accurate steps if the budget covers the span; else coarser ones;
            # else as far as the budget goes (catch up next frame).
            h_abs = min(max(abs(span) / budget, step), coarse)
            n_need = max(1, math.ceil(abs(span) / h_abs - 1e-9))
            h = span / n_need if n_need <= budget else math.copysign(h_abs, span)
            k = min(n_need, Debris.BLOCK, budget)
            budget -= k
            if cache and 0.8 < abs(h) / cache["h"] < 1.25:
                soft2, reach2, a, dist2 = cache["soft2"], cache["reach2"], cache["a"], cache["dist2"]
                age = cache["age"] + 1
            else:
                # Softening: about how far a chunk moves relative to each body
                # in one step, never less than the body's radius.
                V0 = tab.state(now)[1][alive]
                vrel = np.sqrt(np.einsum("nbk,nbk->nb", *(2 * [v[:, None, :] - V0[None, :, :]])))
                soft2 = np.maximum(R[None, :], 2.0 * vrel * abs(h)) ** 2
                reach2 = (R + 2.0 * abs(h) * (float(vrel.max()) + 1.0)) ** 2     # crash check range
                d = P0[None, :, :] - r[:, None, :]
                dist2 = np.einsum("nbk,nbk->nb", d, d)
                a = np.einsum("nbk,nb->nk", d, Debris._inv32(dist2 + soft2) * mu)
                age = cache.get("age", 0) + 1 if cache else 1
            tt = now
            for _ in range(k):
                v = v + 0.5 * h * a
                r_new = r + h * v
                P1 = tab.positions(tt + h)[alive]
                if forward:
                    near = np.flatnonzero(dist2.min(axis=0) < reach2)
                    if near.size:
                        keep = Debris._crashes(clouds, owner, idx, r, r_new, v, P0[near], P1[near],
                                               R[near], alive[near], tt, h)
                        if keep is not None:
                            owner, idx, r_new, v = owner[keep], idx[keep], r_new[keep], v[keep]
                            mu, soft2 = mu[keep], soft2[keep]
                r, tt, P0 = r_new, tt + h, P1
                if idx.size == 0:
                    break
                d = P1[None, :, :] - r[:, None, :]
                dist2 = np.einsum("nbk,nbk->nb", d, d)
                a = np.einsum("nbk,nb->nk", d, Debris._inv32(dist2 + soft2) * mu)
                v = v + 0.5 * h * a
            for i, c in enumerate(clouds):
                sel = owner == i
                c.r[idx[sel]], c.v[idx[sel]] = r[sel], v[sel]
            now = t_block if k == n_need else tt
            if idx.size:
                Debris._cache = {"key": (key[0], eph.version, now, idx.size, forward), "age": age,
                                 "step": step, "coarse": coarse, "tdyn": tdyn, "since": since, "h": abs(h), "soft2": soft2, "reach2": reach2,
                                 "a": a, "dist2": dist2}
        for c in clouds:
            c.t = now

    @staticmethod
    def _inv32(x):
        """x^-1.5, without the (much slower) fractional power."""
        return 1.0 / (x * np.sqrt(x))

    @staticmethod
    def _crashes(clouds, owner, idx, r, r_new, v, P0, P1, R, bodies, tt, h):
        """Chunks that touch a body during this step (closest approach, both
        moving in straight lines): stop them where they hit and log the crash.
        Returns the mask of chunks still flying, or None if none crashed."""
        d0 = r[:, None, :] - P0[None, :, :]
        dd = (r_new[:, None, :] - P1[None, :, :]) - d0
        s_ = np.clip(-np.einsum("nbk,nbk->nb", d0, dd)
                     / np.maximum(np.einsum("nbk,nbk->nb", dd, dd), 1e-30), 0.0, 1.0)
        q = d0 + s_[..., None] * dd
        hit = np.einsum("nbk,nbk->nb", q, q) < R[None, :] ** 2
        if not hit.any():
            return None
        rows = np.flatnonzero(hit.any(axis=1))
        col = np.argmax(hit[rows], axis=1)
        frac = s_[rows, col]
        where = r[rows] + frac[:, None] * (r_new[rows] - r[rows])
        for i in np.unique(owner[rows]):
            c, m = clouds[i], owner[rows] == i
            gone = idx[rows[m]]
            c.dead_at[gone] = tt + frac[m] * h
            c.r[gone], c.v[gone] = where[m], v[rows[m]]
            which = bodies[col[m]]
            for b in np.unique(which):
                c.impacts.append((int(b), int((which == b).sum()), where[m][which == b].mean(axis=0)))
        keep = np.ones(len(idx), dtype=bool)
        keep[rows] = False
        return keep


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