#!/usr/bin/env python3
r"""
PLANET BREAKER
==============
A planet-shooting game on real Newtonian physics.

You run a mass driver on Earth - or a launch station anywhere in the solar
system.  Each level names a target - the Moon, Venus, Mars, Mercury,
Jupiter, Uranus, Saturn, Neptune or Pluto - and you get five shots to
destroy it or knock it out of its orbit.  You choose everything yourself,
to any precision you like: the launch site, the shot's MASS, its launch
SPEED and DIRECTION, and the launch DATE.  Gravity does the rest.  There is
no auto-aim and no "this will hit" indicator: the tracking line shows the
first part of the flight, and after each shot a miss report tells you how
far off you were and on which side.

    pip install pygame numpy
    python main.py               # play
    python main.py --selftest    # headless physics checks
    python main.py --ui-scale 1.25 --fullscreen

Requires Python 3.8+, pygame 2 (or pygame-ce) and numpy.
Run it from this folder (the one containing main.py).


FILES
-----
  main.py            start here: command line, then hands over to the App
  app.py             the window and the main loop; switches between screens
  physics.py         orbits (JPL elements + Kepler), the shot integrator,
                     hit rules, the hidden aim solver, debris and runaways
  levels.py          the nine targets and their star thresholds
  saves.py           best scores (~/.planet_breaker/save.json)
  sounds.py          synthesised sound effects
  ui.py              colours, fonts, units shown to the player, widgets,
                     the camera and drawing the solar system
  effects.py         explosions and banners
  screens/base.py    the Scene base class
  screens/menu.py    title screen and level select
  screens/play.py    the gameplay screen
  screens/help.py    the help overlay
  selftest.py        headless physics checks (python main.py --selftest)

Imports only flow one way, so no file imports another in a circle:
  physics -> levels -> saves / sounds -> ui -> effects -> screens -> app -> main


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

After a MISS, time rewinds to your launch moment and every orbit is
restored (anything destroyed stays), so every correction is made from the
same moment; earlier shots stay on the map.  After a HIT on the target the
game carries on from there - the damage and any change to its orbit stay,
and that moment becomes your new launch moment.


SCORING
-------
        score = 1000 + 1000 * (U / E_spent)^0.2 + 150 per unused shot + tricks

E_spent is the launch kinetic energy (1/2 m v^2) of the shots you fired on
the level.  Clean misses cost nothing; softening-up hits count half.  A
cancelled shot (C, mid-flight) is refunded.  Lighter and slower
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
import sys
from typing import Optional, Sequence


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
        from selftest import run_selftest           # needs numpy only, not pygame
        return run_selftest()
    try:
        import pygame  # noqa: F401
    except ImportError:
        print("Planet Breaker needs pygame:  pip install pygame numpy")
        return 1
    from app import App
    try:
        w, h = (int(v) for v in args.size.lower().split("x"))
    except ValueError:
        parser.error("--size must look like 1360x860")
    App(ui_scale=args.ui_scale, fullscreen=args.fullscreen, size=(w, h)).run(max_frames=args.frames)
    return 0


if __name__ == "__main__":
    sys.exit(main())