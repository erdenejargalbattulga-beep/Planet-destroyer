#!/usr/bin/env python3
r"""
solar_system.py - An N-body Newtonian solar system simulator in Pygame
=======================================================================

OVERVIEW
--------
This program simulates the Sun, the eight planets, Earth's Moon and Pluto
as point masses that pull on each other through Newton's law of universal
gravitation.  Nothing is "on rails": the planets are not moved along
pre-computed ellipses.  Each body only knows its mass, position and
velocity, and the orbits emerge from integrating Newton's equations of
motion step by step.  Kepler's laws, the Sun's wobble around the system's
centre of mass, the Moon's looping path around the Sun and the slow
precession caused by planetary perturbations all fall out of the physics.

On top of that you can:
  * switch to a LOGARITHMIC distance view, so Mercury and Pluto (and an
    interstellar visitor 1000 AU out) all fit on one screen (key G);
  * slow time all the way down to REAL TIME and still get smooth motion
    (keys , and .);
  * LAUNCH your own objects with any mass and velocity - an Earth-mass
    rogue planet, a black-hole-mass intruder, a pebble - and watch the
    system respond.  Collisions merge bodies (key N);
  * FAST-FORWARD, REWIND and REPLAY like a video: hold a key or button to
    race ahead (faster the longer you hold), hold another to rewind, or
    drag the timeline to rewatch any moment (the bar at the bottom).

Run it with:

    pip install pygame numpy
    python solar_system.py              # interactive window
    python solar_system.py --selftest   # headless physics check (no window)
    python solar_system.py --ui-scale 1.5   # bigger text and UI

Text is rendered at your display's real resolution, so it stays sharp with
Windows display scaling (125%, 150%, ...); see enable_hidpi().

Requires Python 3.8+, pygame 2.x (or pygame-ce) and numpy.  Optional:
numba (pip install numba) compiles the physics for a much faster
fast-forward (section 13).


1. THE PHYSICS
--------------
Newton's law of universal gravitation says that body j pulls on body i
with a force

                  G * m_i * m_j
        F_ij  =  ---------------  * r_hat_ij
                    |r_ij|^2

where r_ij = r_j - r_i is the vector from i to j, r_hat_ij is that vector
normalised to unit length, and G = 6.67430e-11 m^3 kg^-1 s^-2.

Gravity obeys superposition: the total force on body i is just the sum of
the pulls from every other body.  Dividing by m_i (Newton's second law,
F = m a) gives the acceleration of body i:

                     ___
                     \       G * m_j * (r_j - r_i)
        a_i  =        >     -----------------------
                     /__        |r_j - r_i|^3
                    j != i

(The cube in the denominator appears because (r_j - r_i) / |r_j - r_i| is
the unit vector, and that extra length factor joins the 1/r^2.)

Note that body i's own mass cancels out - a feather and a planet fall the
same way.  This is the equivalence principle in action.

Every pair of bodies is included, so this is a true N-body simulation:
Jupiter tugs on Saturn, the Moon tugs on the Earth, the planets tug on the
Sun, and any object you launch tugs on everything else.  With N = 11 bodies
there are N*(N-1)/2 = 55 unique pairs, which numpy evaluates in a single
vectorised operation per time step.


2. NUMERICAL INTEGRATION: WHY "LEAPFROG"?
-----------------------------------------
The equations above give accelerations; we need positions over time.  We
solve the coupled ordinary differential equations

        dr/dt = v        dv/dt = a(r)

numerically, by advancing time in small steps of size dt.

The obvious approach, "explicit Euler" (r += v*dt; v += a*dt), is a
disaster for orbits: it adds a little energy every step, so planets
spiral outward and escape.  Fancier general-purpose methods like RK4 are
far more accurate per step but *still* drift in energy over long runs.

This simulator uses the velocity-Verlet / "kick-drift-kick leapfrog"
integrator:

        v(t + dt/2) = v(t)        + a(t)        * dt/2     <- half kick
        r(t + dt)   = r(t)        + v(t + dt/2) * dt       <- full drift
        a(t + dt)   = acceleration evaluated at r(t + dt)
        v(t + dt)   = v(t + dt/2) + a(t + dt)   * dt/2     <- half kick

It is the workhorse of celestial mechanics and molecular dynamics because:

  * It is SYMPLECTIC: it exactly conserves a "shadow" Hamiltonian that is
    very close to the true one.  As a result, the total energy does not
    drift; it merely oscillates by a tiny bounded amount, for millions of
    orbits.  The on-screen "dE/E0" readout lets you watch this.
  * It is TIME-REVERSIBLE: running it with -dt retraces the trajectory
    (press R in the simulator to see the planets go backwards).
  * It is second-order accurate (error ~ dt^2) and needs only ONE force
    evaluation per step, because a(t + dt) is reused as the next step's
    a(t).
  * It conserves linear and angular momentum to round-off.

A fixed time step is used deliberately: changing dt from step to step
breaks the symplectic property.  The default dt is 1 hour, which resolves
even the Moon's 27-day orbit with ~650 steps per revolution.  You can try
larger steps (key D) and watch the energy error grow and the Moon's orbit
degrade - a hands-on lesson in numerical stability.


3. INITIAL CONDITIONS: FROM ORBITAL ELEMENTS TO VECTORS
-------------------------------------------------------
The planets start where they really were at the J2000.0 epoch
(2000-01-01 12:00 TT).  Their orbits are given as Keplerian elements from
NASA JPL's "Approximate Positions of the Planets" table (Standish):

    a      semi-major axis               (size of the ellipse)
    e      eccentricity                  (0 = circle, <1 = ellipse)
    varpi  longitude of perihelion       (orientation of the ellipse)
    L      mean longitude at the epoch   (where the planet is on it)

To turn these into a position and velocity we:

  1. Compute the MEAN anomaly  M = L - varpi.  M grows uniformly in time;
     it is the angle the planet would have if it moved on a circle at
     constant speed.
  2. Solve KEPLER'S EQUATION  M = E - e*sin(E)  for the ECCENTRIC anomaly
     E.  This transcendental equation has no closed-form solution, so we
     use Newton-Raphson iteration (see solve_kepler()).
  3. Write the position and velocity in the "perifocal" frame, whose
     x-axis points at perihelion:
             x = a (cos E - e)              y = a sqrt(1-e^2) sin E
            vx = -sqrt(mu a)/r * sin E     vy = sqrt(mu a)/r * sqrt(1-e^2) cos E
     with r = a (1 - e cos E) and mu = G (M_sun + m_planet).
  4. Rotate by varpi so perihelion points the right way.

Earth's elements in the JPL table describe the Earth-Moon BARYCENTRE, not
Earth itself.  So the Earth-Moon pair is placed in two stages: the pair's
centre of mass goes on the Earth orbit, then the Moon's own elements
(relative to Earth) split it into Earth and Moon, each displaced from the
barycentre in proportion to the other's mass.

Finally, the whole system is shifted into the BARYCENTRIC frame: the
centre of mass is placed at the origin and the total momentum is set to
zero.  Without this the whole solar system would slowly drift off-screen,
because heliocentric starting velocities give the system a net momentum
(mostly from Jupiter).


4. UNITS AND PRECISION
----------------------
Everything inside the physics engine is in SI units: metres, kilograms,
seconds.  Positions reach ~7e12 m (Pluto) and float64 keeps ~16
significant digits, so positions are resolved to about a millimetre -
plenty, even for the Moon.  The display converts to AU, km, days and
years only when drawing text.


5. SIMPLIFICATIONS (WHAT THIS IS NOT)
-------------------------------------
  * 2-D only.  All orbits are projected onto the ecliptic plane; orbital
    inclinations (Pluto's 17 deg, Mercury's 7 deg, the Moon's 5 deg) are
    ignored.  The physics code is dimension-agnostic, so moving to 3-D
    means adding a z column and the inclination/node elements.
  * Point masses.  No planetary oblateness, tides or rotation.
  * Pure Newtonian gravity.  General relativity adds 43 arcseconds per
    century to Mercury's perihelion precession; that is not modelled.
  * Collisions are simple: two touching bodies merge into one (see
    section 10).  There is no fragmentation, no tidal disruption and no
    Roche limit.
  * Only one moon.  Jupiter's moons, for example, orbit in ~1.8 days and
    would need dt of a few minutes, making the whole sim much slower.
  * The starting state comes from mean elements, so after a few decades
    positions differ from a real ephemeris by an amount that grows with
    time.  The orbits remain physically consistent; they just start from
    approximate places.


6. CONTROLS
-----------
    Mouse wheel / PgUp / PgDn   zoom (log view: changes the inner scale r0)
    Shift + mouse wheel         log view: move the outer edge of the screen
    Left-drag / arrow keys      pan (stops following)
    Left-click a body           follow it and show its orbital data
    Right-click / F             stop following (free camera)
    0..9                        follow Sun, Mercury ... Neptune, Pluto
    M                           follow the Moon
    Tab / Shift+Tab             cycle the followed body
    G                           toggle the logarithmic distance view
    Space                       pause / resume
    . or ]   /   , or [         faster / slower time (down to real time)
    hold Shift+.  /  Shift+,    fast-forward / rewind (video-style)
    Video bar (bottom)          the same buttons, plus a timeline to scrub
    R                           reverse the direction of time
    D / Shift+D                 cycle the integration time step dt
    N                           open the launcher (Esc closes it)
      click / drag / release      place / aim + set speed / fire
      mouse wheel while aiming    change the mass
    Delete / Shift+Delete       remove the followed / all launched objects
    T  /  C                     toggle trails / clear trails
    L                           toggle labels
    S                           toggle exaggerated vs. true-scale body sizes
    Home                        reset the camera
    Backspace                   reset the simulation to J2000
    H / F1                      toggle the help overlay
    Esc / Q                     quit


7. CODE MAP
-----------
    Constants & tunables .......... physical constants, display settings
    BodySpec / SOLAR_SYSTEM ....... the data table of bodies
    solve_kepler, elements_to_state, build_initial_state
                                    orbital elements -> state vectors
    NBodySystem ................... the physics engine: forces, leapfrog,
                                    energy, adding/removing bodies,
                                    collision detection and merging,
                                    adaptive sub-stepping
    osculating_elements ........... state vectors -> orbit (for the HUD)
    parse_mass, parse_speed, drag_speed, short_mass, estimate_radius,
    predict_path
                                    helpers for the launcher
    _k_accel, _k_substeps, _k_first_hit, _k_run, init_fast_physics
                                    compiled physics (optional numba)
    Snapshot ...................... one frame of the recording
    Camera ........................ world <-> screen transforms (linear
                                    and logarithmic), zoom, pan
    SolarSystemApp ................ the Pygame app: input, update, render
    run_selftest .................. headless physics validation
    main .......................... command-line entry point


8. THE LOGARITHMIC VIEW (key G)
-------------------------------
The solar system spans a ridiculous range of scales: the Moon is 0.0026 AU
from Earth, Mercury 0.39 AU from the Sun, Pluto up to 49 AU.  On a linear
map, if Pluto fits on screen, the inner planets are a smudge.

The log view keeps every DIRECTION as seen from the view centre but
compresses DISTANCES.  A point at distance r from the centre is drawn at
screen radius

        r_screen = A * log10(1 + r / r0)

  * For r << r0 this is ~ (A / (r0 ln 10)) * r : an ordinary linear map,
    so things near the centre are not distorted.
  * For r >> r0 it is ~ A * log10(r / r0) : every factor of 10 in distance
    takes the same number of screen pixels (A, "pixels per decade").
  * The "1 +" makes r = 0 land exactly at the centre instead of at
    minus infinity, which is why we don't use a bare log(r).

A is chosen automatically so that the "outer edge" distance R_edge
(default 100 AU) lands just inside the window.  So the mouse wheel does not
zoom in the usual sense; it changes r0, deciding how much of the view is
spent on the region near the centre.  Follow Earth (key 3), switch to log
view and scroll in: the Moon's orbit opens up while Neptune stays on screen.
Shift + wheel moves the outer edge, e.g. out to 10,000 AU to watch an
interstellar visitor arrive.  Faint labelled rings mark round distances
from the view centre.

The map is exactly invertible ( r = r0 * (10^(r_screen/A) - 1) ), which is
how mouse clicks are turned back into world positions for the launcher.


9. SLOW MOTION WITHOUT STUTTER
------------------------------
Time warp can go from 10 years per second down to real time (1 s/s), and
the frame rate is capped at TARGET_FPS (200).
That creates a puzzle: the integrator always uses a fixed dt (1 hour by
default) for accuracy and energy conservation, but in real time an hour
of simulation takes an hour of your life.  Stepping only when a full dt has
accumulated would make planets jump once an hour.

The solution separates PHYSICS from RENDERING.  The physics only ever takes
whole, fixed dt steps.  Simulated time owed by the clock but not yet
stepped ("time debt", tau < dt) is handled at draw time by extrapolating
each body along its current motion with a Taylor series:

        r_display = r + v * tau + (1/2) * a * tau^2

The physics state is never touched by this, so accuracy and conservation
are unaffected.  The error is the third-order term ~ (jerk) * tau^3 / 6;
for the Moon with tau = 1 hour that is about 50 metres - invisible even at
the closest zoom.  The clock and date shown also include tau.

Reversing time (key R) is made seamless the same way: we finish the
partly-elapsed step and turn the debt around, so the display doesn't jump.


10. LAUNCHING OBJECTS & COLLISIONS (key N)
------------------------------------------
Press N to open the launcher, then in the map:

    click                   = where the object starts (anywhere - zoom out or
                              use the log view to start it far outside)
    drag                    = direction AND speed: the longer the drag, the
                              faster.  The scale is logarithmic, so every
                              100 px multiplies the speed by 10:
                                 100 px ->     10 km/s
                                 200 px ->    100 km/s
                                 300 px ->  1,000 km/s
                                 400 px -> 10,000 km/s  ... capped at 10% of c
                              Faint rings around the start point mark these.
    mouse wheel (while aiming) = mass, x3.16 per notch (a decade every two
                              notches), from 1 kg up to 1000 Suns
    release                 = launch
    click, no drag          = drop it at rest: it just falls toward the Sun
    right-click / Esc       = cancel the aim

The panel's MASS field shows the current mass and can be typed into
directly (Tab switches fields):
    5e24      1 Mearth      0.3 Mjup      2 Msun      7.3e22 kg     1 Mmoon
The SPEED field normally says 'drag'.  Type a number of km/s into it to fix
the speed exactly; the drag then sets only the direction, and a click
without a drag fires at the Sun.  Speeds are measured relative to the Sun.
Note that Newtonian mechanics gets increasingly wrong above ~10% of the
speed of light; typed speeds are allowed up to c anyway, for fun.

While aiming, a dashed preview shows the path the object would follow
under the Sun's gravity alone.  The real flight includes every planet, and
the planets react to the object too.  The info panel shows the object's
osculating orbit; for an interstellar visitor e > 1 (a hyperbola) and
"v_inf" is its speed far from the Sun.  When a planet is knocked onto an
escape trajectory, or the Moon is torn away from Earth, a message says so.

Collision detection.  At high speed an object can move further than a
planet's diameter in one step and "tunnel" through it.  So instead of only
checking positions at the end of each step, we check the closest approach
DURING the step: over the drift, each pair's separation moves along a
straight line d(s) = d0 + s * dd (0 <= s <= 1), whose minimum is at
s* = clamp(-(d0 . dd) / |dd|^2, 0, 1).  If that minimum distance is below
the sum of the two radii, they collide.  Only pairs involving a launched
object are tested, so the planets pay nothing until you launch something.

Merging.  Colliding bodies stick together (a perfectly inelastic
collision).  The merged body gets
    mass      m = m1 + m2                         (mass conserved)
    velocity  v = (m1 v1 + m2 v2) / m             (momentum conserved)
    position  r = (m1 r1 + m2 r2) / m             (centre of mass unchanged)
    radius    R = (R1^3 + R2^3)^(1/3)             (volume conserved)
The HEAVIER body keeps its identity, so a pebble is absorbed by Earth but a
solar-mass impactor destroys Earth and carries on (with Earth's momentum
added).  The Sun is the one exception: it always keeps its name.  Kinetic
energy is NOT conserved - it would go into heat - so the energy-drift
reference E0 is reset after a merge (and after a launch, which adds energy).

A launched object's radius is estimated from its mass and a typical
density (rocky for small masses, Sun-like for stellar masses); it only
matters for collisions and drawing.


11. HOW TO WRECK A PLANETARY SYSTEM (AND WHY SPEED DOESN'T HELP)
---------------------------------------------------------------
Intuition says "faster = more destructive".  For gravity it's the reverse.
A passing body only pulls on a planet while it is nearby, and the faster it
goes, the less time it spends nearby.  The sideways kick a planet gets from
a body of mass M passing at distance b with speed v is approximately

        dv  ~  2 G M / (b v)            (the "impulse approximation")

Kicks to a planet from a flyby at b = 1 AU (Earth orbits at ~30 km/s):

        intruder        at 30 km/s    at 300 km/s   at 3000 km/s
        1 Earth mass     0.0002 km/s   0.00002       0.000002
        1 Jupiter mass   0.06 km/s     0.006         0.0006
        1 Sun mass       59 km/s       5.9           0.6

So an Earth-mass object barely nudges anything at any speed.  To break
orbits you need a kick comparable to the orbital speed itself: think
stellar masses, slowish (tens to hundreds of km/s), passing close.  A
solar-mass intruder at 30 km/s through the inner system rips it apart; the
same star at 3000 km/s mostly just shakes things.

Speed DOES matter for direct hits: a merger conserves momentum, so a
massive impactor at thousands of km/s carries the wreckage off with it.

Adaptive sub-stepping.  A fast object can cross an entire close encounter
between two hourly steps.  Gravity is then sampled at one arbitrary moment
of the flyby, and the kick comes out wildly wrong (in testing, Earth was
flung at 5,266 km/s after a 3000 km/s solar-mass flyby where the correct
answer is 289 km/s).  So for every pair involving a launched object we
estimate the encounter timescale

        tau = min( r / v_rel ,  sqrt(r^3 / (G (m1 + m2))) )
              crossing time      free-fall time

and, if the step dt is too coarse, the whole system advances in pieces of
at most SUBSTEP_ETA * tau (up to MAX_SUBSTEPS pieces per step).  Far from
everything this costs nothing; during a close pass the HUD shows
"close encounter: dt / n".  The same flyby then comes out at 288 km/s.
Sub-steps make close encounters expensive, so the time warp may slow
down ("CPU-limited") while one is in progress - built-in bullet time.


12. FAST-FORWARD, REWIND AND THE RECORDING (the bar at the bottom)
-------------------------------------------------------------------
The bar works like a video player:

    |<<   HOLD to rewind                         (hold Shift + ,)
    <<    slower                                 ( , )
    >/||  play / pause                           ( Space )
    >>    faster                                 ( . )
    >>|   HOLD to fast-forward                   (hold Shift + .)
    ====  the timeline: drag to scrub through everything recorded
    10 d/s  current playback speed (">> 3 yr/s" while fast-forwarding)

Fast-forward plays the simulation on - nothing is skipped or jumped - just
much faster, for as long as you hold it.  The speed starts at 8x the normal
playback speed and doubles every 0.6 s you keep holding (2x, 4x, 8x ... as
on a video player), up to 100 years per second.  Let go and normal playback
resumes from that moment.  It works while paused too.

How fast can it really go?  Every simulated hour is a physics step, and the
CPU can only do so many per second.  While fast-forwarding, physics gets
whatever is left of each frame after drawing, sized to keep the frame rate
at FAST_FORWARD_FPS (144); past the CPU's limit the speed just stops
growing, and the bar shows the speed actually reached.  With numba
installed the physics is compiled and that limit is many times higher
(section 13).  For faster still, press D for a bigger step (the Moon's
orbit gets less accurate).

Rewind plays the recording backwards, gliding between saved moments (the
positions in between are interpolated), and speeds up the same way.  It
needs no physics, so it is never CPU-limited.  Let go and the simulation
carries on forward from that moment.

The recording.  Every SNAPSHOT_INTERVAL (2 days) of simulated time the
complete state is saved: positions, velocities, masses, which bodies exist,
and so on (about 1 kB each, ~20 MB per simulated century; past
TAPE_MAX_SNAPSHOTS the older part is thinned).  So after a shot you can
rewind to the moment of launch, or drag the timeline there, and watch it
again as often as you like.

Replays are exact.  The physics is deterministic: the same starting state
and the same steps produce bit-for-bit the same numbers (the self-test
checks this, through a close encounter and a collision).  So after
rewinding, playing forward reproduces the recorded future exactly.

Branching.  If you change history - launch something, delete something, or
pick a new dt - the recorded future no longer applies, so it is discarded
from that moment on and recording continues along the new branch (like
re-recording over a tape).  Pink ticks on the timeline mark these moments.
Running time backwards with R also discards the recording it passes,
because collisions can't be un-done by reversing time.

Trails after a jump are rebuilt from the recording.  Snapshots are 2 days
apart, so the rebuilt part of a trail is a bit coarser (most visible for
the Moon); new trail points are full resolution again.


13. PERFORMANCE: WHY NOT THE GPU, AND WHAT NUMBA DOES
------------------------------------------------------
    pip install numba        <- optional, makes fast-forward much faster

Where the time goes.  One physics step for 11 bodies is about 2,000
floating-point operations - roughly 0.2 microseconds of real arithmetic for
a modern core.  With numpy it takes ~25 microseconds, because each numpy
call costs ~0.4 us of fixed overhead no matter how small the array, and a
step makes dozens of calls.  So >95% of the time is bookkeeping, not
maths, and only ONE CPU core is busy - Task Manager shows the CPU far from
"maxed", while that one core is.

Why the GPU can't help.  A GPU is thousands of slow cores; it wins when a
step has thousands of independent pieces of work (e.g. 100,000 stars).
Here a step has 55 pairs of bodies, and steps can't run in parallel with
each other: step 2 needs the result of step 1.  Each hand-off to the GPU
also costs ~10 us of latency - more than the step itself should take.  So
a GPU version would be SLOWER for this problem.

What numba does.  numba compiles the physics loops (_k_accel, _k_substeps,
_k_first_hit, _k_run) to machine code, like C.  Loops become cheap, the
per-call overhead disappears, and thousands of steps run in a single call
(_k_run), with Python only stepping in for recording snapshots, collisions
and trails.  Each pair is also computed once for both bodies (Newton's
third law), halving the work.

  * The first start compiles for a few seconds (a message says so); numba
    caches the result, so later starts are quick.
  * The HUD's "Physics:" line says which engine is running.  Run with
    --no-jit to compare.
  * If numba is missing or anything goes wrong compiling, the program
    says so in that line and uses numpy - it never depends on numba.
  * Results agree with the numpy engine to ~1 cm after a violent
    120-day encounter, and replays stay bit-for-bit exact, because every
    force evaluation - live, after a merge, after a seek - goes through the
    same compiled function.

Drawing.  pygame renders text slowly, so the text panels (HUD, info,
launcher, help) are rendered into images at most 15 times a second
(PANEL_REFRESH) and re-used in between; labels and readouts are cached.
That cut text rendering from ~15 times per frame to ~0.2.
"""

from __future__ import annotations

import argparse
import bisect
import math
import random
import re
import sys
import time
from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import List, Optional, Sequence, Tuple

import numpy as np

try:
    import pygame
except ImportError:  # pragma: no cover - only hit when pygame is missing
    pygame = None

# Optional: numba compiles the physics loop to machine code (section 13).
# Without it everything still works, just with a slower fast-forward.
try:
    import numba as _numba
except Exception:  # not installed, or broken install
    _numba = None


# =============================================================================
# Physical constants (SI units)
# =============================================================================

G = 6.67430e-11            # Newtonian gravitational constant [m^3 kg^-1 s^-2]
AU = 1.495978707e11        # astronomical unit [m] (IAU 2012 exact definition)
DAY = 86_400.0             # one day [s]
YEAR = 365.25 * DAY        # one Julian year [s]

M_SUN = 1.98847e30         # kg
M_JUPITER = 1.89819e27     # kg
M_EARTH = 5.97217e24       # kg
M_MOON = 7.342e22          # kg
C_LIGHT = 299_792_458.0    # speed of light [m/s] - only used to cap launches

# The J2000.0 epoch: the instant at which our orbital elements are valid.
# Simulation time t = 0 corresponds to this moment.  (Strictly this is
# Terrestrial Time, about a minute off UTC - irrelevant for display.)
J2000 = datetime(2000, 1, 1, 12, 0, 0)


# =============================================================================
# Simulation & display tunables
# =============================================================================

TARGET_FPS = 200          # frame-rate cap

# Time warp levels, in simulated SECONDS per real SECOND, from real time
# (1 s/s) up to 10 years per second.  See section 9 for how slow speeds
# stay smooth even though the physics steps a whole hour at a time.
WARP_LEVELS = [1, 10, 60, 600, 3600, 6 * 3600, DAY, 3 * DAY, 10 * DAY,
               30 * DAY, 0.25 * YEAR, YEAR, 4 * YEAR, 10 * YEAR]
DEFAULT_WARP_INDEX = 8     # 10 days per second: one Earth year in ~37 s

# Integration time step choices [s].  Smaller = more accurate but slower.
# The Moon (period 27.3 d) is the fastest body, so it sets the limit.
DT_LEVELS = [15 * 60, 3600, 6 * 3600, DAY, 5 * DAY]
DEFAULT_DT_INDEX = 1       # 1 hour

# Physics may use at most this much wall-clock time per frame.  If the
# requested warp needs more steps than fit in the budget, the leftover sim
# time is dropped, so the UI stays responsive (the HUD then shows the
# warp actually achieved, which will be lower than requested).
SIM_BUDGET_SECONDS = 0.010

# Adaptive sub-stepping for launched objects (section 11).  Each sub-step is
# at most SUBSTEP_ETA of the closest encounter's timescale.  The cap stops
# a single step from freezing the program during an extremely close pass;
# while it is active the HUD shows the sub-step count.
SUBSTEP_ETA = 0.05
MAX_SUBSTEPS = 400

# When the requested warp can't be reached, or while fast-forwarding,
# physics gets whatever is left of each frame after drawing, sized so the
# frame rate stays at least this high (section 13).  With compiled physics
# that is plenty; the slower numpy engine settles for 60 fps to get more
# simulation done per frame.
FAST_FORWARD_FPS = 144
FAST_FORWARD_FPS_NUMPY = 60
MIN_PHYSICS_BUDGET = 0.001              # never starve the physics entirely
# Compiled physics: steps go into a history buffer this many pieces long,
# which trails are drawn from once per frame.
HISTORY_CAPACITY = 32768

# The recording ("tape", section 12).  A snapshot of the full state is kept
# every SNAPSHOT_INTERVAL of simulated time; each is about 1 kB, so 100
# simulated years is ~18,000 snapshots, ~20 MB.  Past TAPE_MAX_SNAPSHOTS the
# older part of the recording is thinned out (every other snapshot dropped).
SNAPSHOT_INTERVAL = 2 * DAY
TAPE_MAX_SNAPSHOTS = 40_000
# Fast-forward / rewind while held (section 12), like a video's >> and <<.
# The speed starts at SHUTTLE_START_FACTOR x the normal playback speed (at
# least SHUTTLE_MIN_RATE) and doubles every SHUTTLE_DOUBLING seconds held,
# up to SHUTTLE_MAX_RATE.  Fast-forward is also limited by the CPU; the bar
# shows the speed actually reached.
SHUTTLE_START_FACTOR = 8.0
SHUTTLE_MIN_RATE = 30 * DAY             # simulated seconds per real second
SHUTTLE_DOUBLING = 0.6                  # seconds of holding per doubling
SHUTTLE_MAX_RATE = 1000 * YEAR

# Trails: how many points per orbit a planet's trail keeps.
TRAIL_POINTS_PER_ORBIT = 360
# Launched objects have no known period, so their trails are sampled by
# geometry instead: a new point whenever the object has moved more than
# this fraction of its distance from the Sun (i.e. ~0.9 degrees of arc as
# seen from the Sun), with a floor so slow drifters don't spam points.
LAUNCH_TRAIL_FRACTION = 0.015
LAUNCH_TRAIL_MIN_STEP = 2.0e7          # m
LAUNCH_TRAIL_LENGTH = 4000             # points

# Camera zoom limits for the linear view, in pixels per metre.
MIN_SCALE = 1e-15          # 1 px = 1e15 m ~ 6700 AU
MAX_SCALE = 1e-3           # 1 px = 1 km
ZOOM_STEP = 1.15           # zoom factor per mouse-wheel notch

# Logarithmic view (section 8).
LOG_R0_DEFAULT = 0.05 * AU             # inner (linear-ish) scale
LOG_R0_LIMITS = (100e3, 20 * AU)       # 100 km .. 20 AU
LOG_EDGE_DEFAULT = 100 * AU            # distance that lands at the window edge
LOG_EDGE_LIMITS = (0.5 * AU, 1e6 * AU)
LOG_FIT_FRACTION = 0.47                # edge distance -> this x min(W, H) px
# Round distances for the reference rings [m].
LOG_RING_DISTANCES = [1e6, 1e7, 1e8, 1e9, 1e10,
                      0.1 * AU, AU, 10 * AU, 100 * AU, 1e3 * AU, 1e4 * AU, 1e5 * AU]

# "Exaggerated" body size mode.  Real bodies are invisibly small compared
# with their orbits (Earth would be 0.0004 px wide when 1 AU = 100 px), so
# by default we draw each body with a radius that grows with the LOG of
# its true radius: big bodies still look bigger, but everything is visible.
EXAG_BASE_PX = 3.0         # radius for a 1000 km body
EXAG_PX_PER_DECADE = 5.0   # extra pixels for each 10x in true radius

# Launcher.
MASS_UNITS = {
    "": 1.0, "kg": 1.0,
    "mmoon": M_MOON,
    "mearth": M_EARTH, "me": M_EARTH,
    "mjup": M_JUPITER, "mj": M_JUPITER,
    "msun": M_SUN, "ms": M_SUN,
}
LAUNCH_COLORS = [(255, 95, 205), (120, 255, 150), (255, 245, 110),
                 (110, 235, 255), (255, 150, 70), (190, 140, 255)]
PREVIEW_MAX_POINTS = 1500
ESCAPE_CONFIRM_TIME = 60 * DAY         # must stay unbound this long to be announced
DEFAULT_LAUNCH_MASS = "1 Msun"         # big enough to actually wreck things
DRAG_PX_PER_DECADE = 100.0             # drag length per x10 in speed (100% UI)
DRAG_MAX_SPEED = 0.1 * 299_792_458.0   # m/s; 10% of light speed
MASS_WHEEL_FACTOR = 10 ** 0.5          # one wheel notch while aiming = x3.16
MASS_LIMITS = (1.0, 1000 * 1.98847e30) # 1 kg .. 1000 suns

# Text sizes at 100% display scaling.  They are multiplied by the UI scale
# (see enable_hidpi), so they look the same size on any display - just sharp.
UI_FONT_SIZE = 16
UI_FONT_SIZE_SMALL = 14
PANEL_REFRESH = 1 / 15      # text panels are re-rendered at most this often [s]

BACKGROUND = (5, 6, 14)
HUD_TEXT = (215, 222, 240)
HUD_DIM = (140, 150, 175)
HUD_WARN = (255, 170, 90)
HUD_ACCENT = (255, 214, 92)


# =============================================================================
# The data table
# =============================================================================

@dataclass(frozen=True)
class BodySpec:
    """Static description of one body: physical data plus its starting orbit.

    Attributes:
        name:       display name.
        mass:       mass [kg].  The physics engine holds the live value
                    (masses change when bodies merge); this copy is kept in
                    sync for display.
        radius:     mean radius [m].  Used for drawing and collisions.
        color:      RGB tuple used for the body and (dimmed) its trail.
        parent:     name of the body it orbits, or None for the central star.
                    Launched objects use the star as their reference body.
        a:          semi-major axis of the orbit around the parent [m].
        e:          orbital eccentricity (dimensionless, 0 <= e < 1).
        varpi_deg:  longitude of periapsis [degrees].
        L_deg:      mean longitude at J2000 [degrees].
        launched:   True for objects the user fired in with the launcher.
    """
    name: str
    mass: float
    radius: float
    color: Tuple[int, int, int]
    parent: Optional[str] = None
    a: float = 0.0
    e: float = 0.0
    varpi_deg: float = 0.0
    L_deg: float = 0.0
    launched: bool = False


# Orbital elements: JPL "Keplerian Elements for Approximate Positions of the
# Major Planets" (E. M. Standish), valid 1800-2050, epoch J2000.
# Masses/radii: NASA planetary fact sheets.  Moon: mean elements at J2000.
# The order of this list is also the order of the arrays in the physics
# engine, and the order Tab cycles through.  The star must come first.
SOLAR_SYSTEM: List[BodySpec] = [
    BodySpec("Sun",     M_SUN,      6.9570e8, (255, 214, 92)),
    BodySpec("Mercury", 3.3011e23,  2.4397e6, (176, 170, 165), "Sun",
             0.38709927 * AU, 0.20563593,  77.45779628, 252.25032350),
    BodySpec("Venus",   4.8675e24,  6.0518e6, (232, 204, 145), "Sun",
             0.72333566 * AU, 0.00677672, 131.60246718, 181.97909950),
    BodySpec("Earth",   M_EARTH,    6.3710e6, (88, 145, 255),  "Sun",
             1.00000261 * AU, 0.01671123, 102.93768193, 100.46457166),
    BodySpec("Moon",    M_MOON,     1.7374e6, (205, 205, 210), "Earth",
             3.84399e8,       0.0549,      83.3532,      218.3165),
    BodySpec("Mars",    6.4171e23,  3.3895e6, (225, 105, 65),  "Sun",
             1.52371034 * AU, 0.09339410, -23.94362959,  -4.55343205),
    BodySpec("Jupiter", M_JUPITER,  6.9911e7, (220, 182, 140), "Sun",
             5.20288700 * AU, 0.04838624,  14.72847983,  34.39644051),
    BodySpec("Saturn",  5.6834e26,  5.8232e7, (234, 212, 152), "Sun",
             9.53667594 * AU, 0.05386179,  92.59887831,  49.95424423),
    BodySpec("Uranus",  8.6810e25,  2.5362e7, (150, 222, 232), "Sun",
             19.18916464 * AU, 0.04725744, 170.95427630, 313.23810451),
    BodySpec("Neptune", 1.02413e26, 2.4622e7, (90, 120, 245),  "Sun",
             30.06992276 * AU, 0.00859048,  44.96476227, -55.12002969),
    BodySpec("Pluto",   1.303e22,   1.1883e6, (205, 175, 145), "Sun",
             39.48211675 * AU, 0.24882730, 224.06891629, 238.92903833),
]


# =============================================================================
# Orbital elements -> position & velocity
# =============================================================================

def solve_kepler(mean_anomaly: float, e: float, tol: float = 1e-13) -> float:
    """Solve Kepler's equation  M = E - e*sin(E)  for the eccentric anomaly E.

    Uses Newton-Raphson on f(E) = E - e sin E - M, whose derivative is
    f'(E) = 1 - e cos E.  For e < 1, f is monotonic, so the root is unique
    and Newton's method converges quadratically - typically in 3-5
    iterations to machine precision.

    Args:
        mean_anomaly: M in radians (any value; it is wrapped to [-pi, pi]).
        e:            eccentricity, 0 <= e < 1.
        tol:          convergence tolerance on E [rad].

    Returns:
        The eccentric anomaly E in radians.
    """
    M = math.remainder(mean_anomaly, 2.0 * math.pi)   # wrap to [-pi, pi]
    # Starting guess: E = M is excellent for small e; for very eccentric
    # orbits E = +/-pi is more robust.
    E = M if e < 0.8 else math.copysign(math.pi, M)
    for _ in range(50):
        f = E - e * math.sin(E) - M
        f_prime = 1.0 - e * math.cos(E)
        delta = -f / f_prime
        E += delta
        if abs(delta) < tol:
            break
    return E


def elements_to_state(a: float, e: float, varpi_deg: float, L_deg: float,
                      mu: float) -> Tuple[np.ndarray, np.ndarray]:
    """Convert 2-D Keplerian orbital elements into position & velocity.

    The result is relative to the body being orbited (the "focus").

    Args:
        a:          semi-major axis [m].
        e:          eccentricity.
        varpi_deg:  longitude of periapsis [deg]: the direction of closest
                    approach, measured from the reference x-axis.
        L_deg:      mean longitude [deg] = varpi + mean anomaly.
        mu:         gravitational parameter G*(M_focus + m_body) [m^3/s^2].
                    Using the SUM of both masses is what makes the two-body
                    problem exact (each body orbits the common barycentre).

    Returns:
        (position [m], velocity [m/s]) as length-2 numpy arrays.
    """
    varpi = math.radians(varpi_deg)
    M = math.radians(L_deg) - varpi        # mean anomaly
    E = solve_kepler(M, e)                 # eccentric anomaly
    cos_E, sin_E = math.cos(E), math.sin(E)
    sqrt_1me2 = math.sqrt(1.0 - e * e)

    # Distance from the focus.
    r = a * (1.0 - e * cos_E)

    # Position in the perifocal frame (x toward periapsis).
    x_p = a * (cos_E - e)
    y_p = a * sqrt_1me2 * sin_E

    # Velocity in the perifocal frame.  Derived by differentiating the
    # position w.r.t. time, using dE/dt = n / (1 - e cos E) with mean
    # motion n = sqrt(mu / a^3).  Simplifies to the expressions below.
    k = math.sqrt(mu * a) / r
    vx_p = -k * sin_E
    vy_p = k * sqrt_1me2 * cos_E

    # Rotate the perifocal frame by varpi into the reference frame.
    c, s = math.cos(varpi), math.sin(varpi)
    pos = np.array([c * x_p - s * y_p, s * x_p + c * y_p])
    vel = np.array([c * vx_p - s * vy_p, s * vx_p + c * vy_p])
    return pos, vel


def build_initial_state(specs: Sequence[BodySpec]
                        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create the starting mass, position and velocity arrays.

    Steps:
      1. The central star (parent None) starts at the origin, at rest.
      2. Each planet is placed on its heliocentric orbit.  If it has moons,
         its elements are treated as describing the planet+moons
         barycentre (true for JPL's Earth elements), so mu includes the
         moon masses.
      3. Each moon is placed relative to its planet, and the pair is split
         around their common barycentre: the planet is displaced by
         -m_moon/(m_p + m_moon) * r_rel and the moon by
         +m_p/(m_p + m_moon) * r_rel (same rule for velocities).  This
         keeps the pair's centre of mass exactly where step 2 put it.
         (With several moons per planet, applying this one moon at a time
         would be a small approximation; here there is only one.)
      4. Shift everything into the barycentric frame (centre of mass at
         the origin, zero total momentum).

    Returns:
        masses (N,), positions (N, 2), velocities (N, 2) - all SI units.
    """
    n = len(specs)
    index = {s.name: i for i, s in enumerate(specs)}
    masses = np.array([s.mass for s in specs], dtype=float)
    pos = np.zeros((n, 2))
    vel = np.zeros((n, 2))

    star = next(s for s in specs if s.parent is None)

    # --- Pass 1: bodies orbiting the star -------------------------------
    for i, s in enumerate(specs):
        if s.parent != star.name:
            continue
        moons_mass = sum(c.mass for c in specs if c.parent == s.name)
        mu = G * (star.mass + s.mass + moons_mass)
        pos[i], vel[i] = elements_to_state(s.a, s.e, s.varpi_deg, s.L_deg, mu)
        pos[i] += pos[index[star.name]]
        vel[i] += vel[index[star.name]]

    # --- Pass 2: moons, split around their planet's barycentre ----------
    for i, s in enumerate(specs):
        if s.parent is None or s.parent == star.name:
            continue
        p = index[s.parent]
        m_p, m_s = masses[p], masses[i]
        mu = G * (m_p + m_s)
        r_rel, v_rel = elements_to_state(s.a, s.e, s.varpi_deg, s.L_deg, mu)
        bary_r, bary_v = pos[p].copy(), vel[p].copy()
        frac_planet = m_s / (m_p + m_s)    # how far the planet is displaced
        frac_moon = m_p / (m_p + m_s)      # how far the moon is displaced
        pos[p] = bary_r - frac_planet * r_rel
        vel[p] = bary_v - frac_planet * v_rel
        pos[i] = bary_r + frac_moon * r_rel
        vel[i] = bary_v + frac_moon * v_rel

    # --- Pass 3: move to the barycentric frame --------------------------
    total_mass = masses.sum()
    com_pos = (masses[:, None] * pos).sum(axis=0) / total_mass
    com_vel = (masses[:, None] * vel).sum(axis=0) / total_mass
    pos -= com_pos
    vel -= com_vel
    return masses, pos, vel


# =============================================================================
# Compiled physics kernels (section 13)
# =============================================================================
#
# These functions do the same physics as NBodySystem's numpy code, written
# as plain loops over bodies.  As ordinary Python that would be SLOW, but
# numba compiles them to machine code (like C), where loops are cheap and
# there is no per-call overhead - roughly 20-50x faster for our 11 bodies.
#
# They only use simple loops, floats and numpy arrays so numba can compile
# them.  If numba is missing, they remain plain Python functions (used by
# the self-test to check their logic) and the app uses numpy instead.

def _maybe_jit(fn):
    """Compile with numba when available (cached to disk after the first run)."""
    if _numba is None:
        return fn
    return _numba.njit(cache=True, nogil=True)(fn)


class _FastPhysics:
    """Whether the compiled kernels are in use, and why (shown in the HUD)."""
    enabled = False
    reason = "not initialised"


FAST = _FastPhysics()


@_maybe_jit
def _k_accel(pos, gm, out):
    """Accelerations into `out`, visiting each PAIR once.

    Newton's third law: the pull of j on i and of i on j share the same
    vector and 1/r^3, so we compute them together (half the work of the
    all-pairs numpy version).
    """
    n = pos.shape[0]
    for i in range(n):
        out[i, 0] = 0.0
        out[i, 1] = 0.0
    for i in range(n):
        xi = pos[i, 0]
        yi = pos[i, 1]
        for j in range(i + 1, n):
            dx = pos[j, 0] - xi
            dy = pos[j, 1] - yi
            r2 = dx * dx + dy * dy
            if r2 < 1e-30:
                r2 = 1e-30
            inv_r3 = 1.0 / (r2 * math.sqrt(r2))
            out[i, 0] += gm[j] * dx * inv_r3
            out[i, 1] += gm[j] * dy * inv_r3
            out[j, 0] -= gm[i] * dx * inv_r3
            out[j, 1] -= gm[i] * dy * inv_r3


@_maybe_jit
def _k_substeps(pos, vel, m, launched, dt_abs, eta, max_sub):
    """Compiled version of NBodySystem.substeps_for (section 11)."""
    n = pos.shape[0]
    tau_min = np.inf
    found = False
    for li in range(n):
        if not launched[li]:
            continue
        found = True
        for j in range(n):
            if j == li:
                continue
            dx = pos[j, 0] - pos[li, 0]
            dy = pos[j, 1] - pos[li, 1]
            r = math.sqrt(dx * dx + dy * dy)
            dvx = vel[j, 0] - vel[li, 0]
            dvy = vel[j, 1] - vel[li, 1]
            v = math.sqrt(dvx * dvx + dvy * dvy)
            tau = np.inf
            if v > 0.0:
                tau = r / v
            msum = m[li] + m[j]
            if msum > 0.0:
                t_ff = math.sqrt(r * r * r / (G * msum))
                if t_ff < tau:
                    tau = t_ff
            if tau < tau_min:
                tau_min = tau
    if not found or tau_min == np.inf:
        return 1
    if tau_min <= 0.0:
        return max_sub
    x = dt_abs / (eta * tau_min)
    if x >= max_sub:
        return max_sub
    k = int(math.ceil(x))
    if k < 1:
        k = 1
    return k


@_maybe_jit
def _k_first_hit(pos, vhalf, R, launched, h):
    """Compiled swept collision test (see NBodySystem._first_collision).

    Returns (launched index, other index) of the earliest contact during
    the coming drift of length h, or (-1, -1).
    """
    n = pos.shape[0]
    best = 2.0
    bi = -1
    bj = -1
    for li in range(n):
        if not launched[li]:
            continue
        for j in range(n):
            if j == li:
                continue
            d0x = pos[j, 0] - pos[li, 0]
            d0y = pos[j, 1] - pos[li, 1]
            ddx = (vhalf[j, 0] - vhalf[li, 0]) * h
            ddy = (vhalf[j, 1] - vhalf[li, 1]) * h
            dd2 = ddx * ddx + ddy * ddy
            s = 0.0
            if dd2 > 0.0:
                s = -(d0x * ddx + d0y * ddy) / dd2
                if s < 0.0:
                    s = 0.0
                elif s > 1.0:
                    s = 1.0
            cx = d0x + s * ddx
            cy = d0y + s * ddy
            rs = R[li] + R[j]
            if cx * cx + cy * cy <= rs * rs and s < best:
                best = s
                bi = li
                bj = j
    return bi, bj


@_maybe_jit
def _k_run(pos, vel, acc, gm, m, R, launched, t, dt, debt, t_snap, max_pieces,
           eta, max_sub, hist_t, hist_pos, offset, vhalf):
    """Advance many leapfrog steps in one compiled call.

    Exactly the app's stepping rule: each piece is dt, or dt/n during a
    close encounter, taken while the time debt covers it.  pos, vel and acc
    are updated in place; after each piece the time and every position are
    written to hist_t / hist_pos (starting at `offset`) so Python can draw
    trails afterwards without being called per step.

    Stops and returns (pieces done, t, debt, status, h, max sub-steps):
        status 0  the debt is paid, or max_pieces were taken
        status 1  the NEXT piece (size h, nothing applied yet) contains a
                  collision; Python takes that piece itself, merging bodies
        status 2  a recording snapshot is due (t reached t_snap)
    """
    n = pos.shape[0]
    sign = 1.0
    if dt < 0.0:
        sign = -1.0
    dt_abs = abs(dt)
    any_launched = False
    for i in range(n):
        if launched[i]:
            any_launched = True
    k = 0
    nsub_max = 1
    while k < max_pieces:
        nsub = 1
        if any_launched:
            nsub = _k_substeps(pos, vel, m, launched, dt_abs, eta, max_sub)
        h_abs = dt_abs / nsub
        if debt < h_abs:
            return k, t, debt, 0, 0.0, nsub_max
        h = sign * h_abs
        for i in range(n):                                   # half kick
            vhalf[i, 0] = vel[i, 0] + 0.5 * h * acc[i, 0]
            vhalf[i, 1] = vel[i, 1] + 0.5 * h * acc[i, 1]
        if any_launched:
            bi, bj = _k_first_hit(pos, vhalf, R, launched, h)
            if bi >= 0:
                if nsub > nsub_max:
                    nsub_max = nsub
                return k, t, debt, 1, h, nsub_max
        for i in range(n):                                   # drift
            vel[i, 0] = vhalf[i, 0]
            vel[i, 1] = vhalf[i, 1]
            pos[i, 0] += h * vel[i, 0]
            pos[i, 1] += h * vel[i, 1]
        _k_accel(pos, gm, acc)                               # new forces
        for i in range(n):                                   # half kick
            vel[i, 0] += 0.5 * h * acc[i, 0]
            vel[i, 1] += 0.5 * h * acc[i, 1]
        t += h
        debt -= h_abs
        hist_t[offset + k] = t
        for i in range(n):
            hist_pos[offset + k, i, 0] = pos[i, 0]
            hist_pos[offset + k, i, 1] = pos[i, 1]
        k += 1
        if nsub > nsub_max:
            nsub_max = nsub
        if sign > 0.0 and t >= t_snap:
            return k, t, debt, 2, 0.0, nsub_max
    return k, t, debt, 0, 0.0, nsub_max


def init_fast_physics(enable: bool = True) -> bool:
    """Compile the kernels and check them against numpy before trusting them.

    Compiling takes a few seconds the first time; numba caches the result
    on disk, so later starts are quick.  Any failure (numba missing, a
    compile error, a result mismatch) just leaves FAST.enabled False and the
    numpy engine in charge - the program never depends on numba.
    """
    FAST.enabled = False
    if not enable:
        FAST.reason = "numpy (compiled physics disabled with --no-jit)"
        return False
    if _numba is None:
        FAST.reason = "numpy (pip install numba for a much faster fast-forward)"
        return False
    try:
        t0 = time.perf_counter()
        masses, pos, vel = build_initial_state(SOLAR_SYSTEM)
        radii = np.array([s.radius for s in SOLAR_SYSTEM])
        ref = NBodySystem(masses, pos, vel, radii=radii)       # numpy accelerations
        out = np.empty_like(ref.pos)
        _k_accel(ref.pos, ref.gm, out)
        err = float(np.max(np.abs(out - ref.acc)) / np.max(np.abs(ref.acc)))
        if not err < 1e-12:
            raise RuntimeError(f"compiled accelerations differ from numpy ({err:.1e})")
        # Compile the run kernel with the exact argument types the app uses,
        # exercising the launched-object paths too.
        n = len(masses)
        launched = np.zeros(n, dtype=bool)
        launched[-1] = True
        hist_t = np.empty(16)
        hist_pos = np.empty((16, n, 2))
        _k_run(ref.pos.copy(), ref.vel.copy(), out, ref.gm, ref.m, ref.R, launched,
               0.0, 3600.0, 4 * 3600.0, -math.inf, 16, SUBSTEP_ETA, MAX_SUBSTEPS,
               hist_t, hist_pos, 0, np.empty((n, 2)))
        FAST.enabled = True
        FAST.reason = (f"compiled with numba {_numba.__version__} "
                       f"({time.perf_counter() - t0:.1f} s)")
    except Exception as exc:  # pragma: no cover - depends on the user's numba
        FAST.enabled = False
        FAST.reason = f"numpy (numba failed: {type(exc).__name__}: {exc})"
    return FAST.enabled


# =============================================================================
# The physics engine
# =============================================================================

class NBodySystem:
    """Direct-summation N-body gravity with a leapfrog (velocity-Verlet) integrator.

    State is kept in numpy arrays so that all pairwise forces are computed
    in a handful of vectorised operations rather than Python loops.  Bodies
    can be added (launched) and removed (deleted or merged) at any time.

    Attributes:
        m        (N,)    masses [kg]
        gm       (N,)    G * m  [m^3/s^2], precomputed
        pos      (N, 2)  positions [m]
        vel      (N, 2)  velocities [m/s]
        acc      (N, 2)  accelerations at the current positions [m/s^2]
        R        (N,)    physical radii [m] (collisions only)
        launched (N,)    bool: True for user-launched objects.  Collision
                         checks only involve pairs with a launched object.
        t                simulation time since J2000 [s]
    """

    def __init__(self, masses: np.ndarray, pos: np.ndarray, vel: np.ndarray,
                 radii: Optional[np.ndarray] = None):
        self.m = np.asarray(masses, dtype=float).copy()
        self.gm = G * self.m
        self.pos = np.array(pos, dtype=float)
        self.vel = np.array(vel, dtype=float)
        n = len(self.m)
        self.R = np.zeros(n) if radii is None else np.asarray(radii, dtype=float).copy()
        self.launched = np.zeros(n, dtype=bool)
        self.t = 0.0
        # Leapfrog needs a(t) at the start of each step.  We compute it
        # once here; afterwards each step leaves a(t+dt) ready for the next.
        self.acc = self.compute_accelerations(self.pos)

    @property
    def n(self) -> int:
        return len(self.m)

    # ------------------------------------------------------------- forces

    def compute_accelerations(self, pos: np.ndarray) -> np.ndarray:
        """Gravitational acceleration of every body due to all the others.

        Implements  a_i = sum_{j != i} G m_j (r_j - r_i) / |r_j - r_i|^3.

        Shapes (N bodies, 2 dimensions):
            d      (N, N, 2)  d[i, j] = r_j - r_i  (vector from i to j)
            r2     (N, N)     squared distances
            inv_r3 (N, N)     1 / |r_ij|^3, with 0 on the diagonal so a body
                              exerts no force on itself

        When the compiled kernels are active, EVERY force evaluation goes
        through _k_accel instead - live play, merges, restores alike - so a
        replay from the recording repeats the exact same arithmetic and
        stays bit-for-bit identical (section 12).
        """
        if FAST.enabled:
            out = np.empty_like(pos)
            _k_accel(pos, self.gm, out)
            return out
        # Broadcasting builds every pairwise separation at once:
        #   pos[None, :, :][i, j] = r_j  and  pos[:, None, :][i, j] = r_i
        d = pos[None, :, :] - pos[:, None, :]
        r2 = np.einsum("ijk,ijk->ij", d, d)    # squared lengths, (N, N)
        np.fill_diagonal(r2, 1.0)              # avoid 0/0 on the diagonal...
        # (Two distinct bodies at exactly the same point would also divide
        # by zero; the collision check merges them long before that.)
        r2 = np.maximum(r2, 1e-30)
        inv_r3 = r2 ** -1.5
        np.fill_diagonal(inv_r3, 0.0)          # ...then zero self-interaction
        # Weight each separation by G*m_j/r^3 and sum over j.
        return np.einsum("ij,ijk->ik", inv_r3 * self.gm[None, :], d)

    # ---------------------------------------------------------- integrate

    def step(self, dt: float) -> Optional[Tuple[int, int]]:
        """Advance the system by dt seconds (dt may be negative).

        Kick-drift-kick leapfrog - see section 2 of the module docstring -
        with a collision check during the drift (section 10).

        Returns:
            None normally.  If two bodies collided and were merged, returns
            (survivor, removed): `removed` is the index the deleted body had
            BEFORE deletion, `survivor` is the merged body's index AFTER it.
        """
        self.vel += 0.5 * dt * self.acc                  # half kick
        hit = self._first_collision(dt) if self.launched.any() else None
        self.pos += dt * self.vel                        # drift
        event = self.merge(*hit) if hit else None        # stick together
        self.acc = self.compute_accelerations(self.pos)  # new forces
        self.vel += 0.5 * dt * self.acc                  # half kick
        self.t += dt
        return event

    def substeps_for(self, dt: float) -> int:
        """How many pieces dt must be split into for launched objects (section 11).

        A launched object needs small steps when it is close to another body
        RELATIVE TO ITS SPEED.  For every pair (launched object l, body j):

            crossing time   t_cross = r / v_rel      (time to cover the gap)
            free-fall time  t_ff    = sqrt(r^3 / (G (m_l + m_j)))
                                                     (time for gravity to bend
                                                      the path substantially)

        The encounter's timescale is the smaller of the two, and each
        sub-step should be a small fraction (SUBSTEP_ETA) of it.  Far from
        everything, or with no launched objects, this returns 1, so the
        normal fixed-step leapfrog is used unchanged.
        """
        if not self.launched.any():
            return 1
        if FAST.enabled:   # same rule, compiled (identical to the run kernel's)
            return int(_k_substeps(self.pos, self.vel, self.m, self.launched,
                                   abs(dt), SUBSTEP_ETA, MAX_SUBSTEPS))
        L = np.flatnonzero(self.launched)
        d = self.pos[None, :, :] - self.pos[L][:, None, :]            # (L, N, 2)
        dv = self.vel[None, :, :] - self.vel[L][:, None, :]
        r = np.sqrt(np.einsum("lnk,lnk->ln", d, d))
        v = np.sqrt(np.einsum("lnk,lnk->ln", dv, dv))
        msum = self.m[L][:, None] + self.m[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            t_cross = np.where(v > 0, r / v, np.inf)
            t_ff = np.where(msum > 0, np.sqrt(r ** 3 / (G * msum)), np.inf)
        tau = np.minimum(t_cross, t_ff)
        tau[np.arange(len(L)), L] = np.inf                           # skip self
        tau_min = float(tau.min())
        if not np.isfinite(tau_min) or tau_min <= 0:
            return 1 if not np.isfinite(tau_min) else MAX_SUBSTEPS
        n = math.ceil(abs(dt) / (SUBSTEP_ETA * tau_min))
        return int(min(max(n, 1), MAX_SUBSTEPS))

    def advance(self, dt: float) -> Tuple[List[Tuple[int, int]], int]:
        """Advance by dt, automatically sub-stepping during close encounters.

        Returns:
            (merge events in the order they happened, number of sub-steps).
            Each event is a (survivor, removed) pair as returned by step().
        """
        n = self.substeps_for(dt)
        h = dt / n
        events = []
        for _ in range(n):
            event = self.step(h)
            if event is not None:
                events.append(event)
        return events, n

    # --------------------------------------------------------- collisions

    def _first_collision(self, dt: float) -> Optional[Tuple[int, int]]:
        """Find the earliest collision during the coming drift, if any.

        During the drift every body moves in a straight line, so the
        separation of a pair is d(s) = d0 + s * dd for s in [0, 1], where
        d0 is the current separation and dd = (v_j - v_i) * dt.  Its minimum
        is at s* = clamp(-(d0 . dd) / |dd|^2, 0, 1).  The pair collides if
        |d(s*)| <= R_i + R_j.  This "swept" test catches fast objects that
        would otherwise jump clean through a planet within a single step.

        Only rows for launched objects are built: an (L, N, 2) array where L
        is the number of launched objects.
        """
        L = np.flatnonzero(self.launched)
        d0 = self.pos[None, :, :] - self.pos[L][:, None, :]          # (L, N, 2)
        dd = (self.vel[None, :, :] - self.vel[L][:, None, :]) * dt
        dd2 = np.einsum("lnk,lnk->ln", dd, dd)
        dot = np.einsum("lnk,lnk->ln", d0, dd)
        s = np.divide(-dot, dd2, out=np.zeros_like(dot), where=dd2 > 0)
        s = np.clip(s, 0.0, 1.0)
        closest = d0 + s[..., None] * dd
        dmin2 = np.einsum("lnk,lnk->ln", closest, closest)
        rsum = self.R[L][:, None] + self.R[None, :]
        hit = dmin2 <= rsum ** 2
        hit[np.arange(len(L)), L] = False            # a body can't hit itself
        if not hit.any():
            return None
        # The earliest contact in the step wins; others are caught next step.
        k, j = np.unravel_index(np.argmin(np.where(hit, s, np.inf)), hit.shape)
        return int(L[k]), int(j)

    def merge(self, a: int, b: int) -> Tuple[int, int]:
        """Merge bodies a and b in a perfectly inelastic collision.

        Mass and momentum are conserved, the centre of mass doesn't move,
        and volumes add.  Which identity survives: the HEAVIER body, so a
        small impactor is absorbed by a planet but a big one destroys it.
        The one exception is body 0, the central star, which always keeps
        its identity (the rest of the program relies on it being index 0).

        Returns:
            (survivor index after deletion, removed index before deletion).
        """
        def rank(i):
            return (i == 0, self.m[i])
        keep, gone = (a, b) if rank(a) >= rank(b) else (b, a)
        m1, m2 = self.m[keep], self.m[gone]
        total = m1 + m2
        w1, w2 = (m1 / total, m2 / total) if total > 0 else (0.5, 0.5)
        self.pos[keep] = w1 * self.pos[keep] + w2 * self.pos[gone]
        self.vel[keep] = w1 * self.vel[keep] + w2 * self.vel[gone]
        self.m[keep] = total
        self.gm[keep] = G * total
        self.R[keep] = (self.R[keep] ** 3 + self.R[gone] ** 3) ** (1.0 / 3.0)
        # The survivor keeps its own launched flag: a planet that swallows an
        # impactor is still a planet; an impactor that destroys a planet is
        # still a launched object (and still gets collision checks).
        self._delete(gone)
        return (keep - 1 if gone < keep else keep), gone

    # ------------------------------------------------- adding & removing

    def add_body(self, mass: float, pos, vel, radius: float, launched: bool = True) -> int:
        """Append a new body; returns its index."""
        self.m = np.append(self.m, float(mass))
        self.gm = G * self.m
        self.pos = np.vstack([self.pos, np.asarray(pos, dtype=float)])
        self.vel = np.vstack([self.vel, np.asarray(vel, dtype=float)])
        self.R = np.append(self.R, float(radius))
        self.launched = np.append(self.launched, bool(launched))
        self.acc = self.compute_accelerations(self.pos)
        return self.n - 1

    def remove_body(self, i: int) -> None:
        """Delete body i (no merge) and refresh the forces."""
        self._delete(i)
        self.acc = self.compute_accelerations(self.pos)

    def _delete(self, i: int) -> None:
        self.m = np.delete(self.m, i)
        self.gm = np.delete(self.gm, i)
        self.pos = np.delete(self.pos, i, axis=0)
        self.vel = np.delete(self.vel, i, axis=0)
        self.acc = np.delete(self.acc, i, axis=0)
        self.R = np.delete(self.R, i)
        self.launched = np.delete(self.launched, i)

    # ---------------------------------------------------- diagnostics

    def kinetic_energy(self) -> float:
        """Total kinetic energy  K = sum 1/2 m v^2  [J]."""
        return 0.5 * float(np.sum(self.m * np.einsum("ij,ij->i", self.vel, self.vel)))

    def potential_energy(self) -> float:
        """Total gravitational potential energy  U = -sum_{i<j} G m_i m_j / r_ij  [J].

        The full (N, N) matrix counts every pair twice, hence the 0.5.
        """
        d = self.pos[None, :, :] - self.pos[:, None, :]
        r = np.sqrt(np.einsum("ijk,ijk->ij", d, d))
        np.fill_diagonal(r, 1.0)
        pair = self.gm[:, None] * self.m[None, :] / np.maximum(r, 1e-15)
        np.fill_diagonal(pair, 0.0)
        return -0.5 * float(pair.sum())

    def total_energy(self) -> float:
        """K + U.  For a bound system this is negative and should stay constant."""
        return self.kinetic_energy() + self.potential_energy()

    def total_momentum(self) -> np.ndarray:
        """Total linear momentum [kg m/s]; ~0 in the barycentric frame."""
        return (self.m[:, None] * self.vel).sum(axis=0)


# =============================================================================
# Position & velocity -> orbital elements (for the info panel)
# =============================================================================

def osculating_elements(r: np.ndarray, v: np.ndarray, mu: float
                        ) -> Tuple[float, float, Optional[float]]:
    """Compute the instantaneous ("osculating") orbit from a relative state.

    The osculating orbit is the Kepler conic the body WOULD follow if all
    other bodies vanished right now.  Because of perturbations it changes
    slowly over time, which is exactly what makes it interesting to watch.

    Uses:
        specific orbital energy   eps = v^2/2 - mu/r     (vis-viva)
        semi-major axis           a   = -mu / (2 eps)
        eccentricity vector       e   = ((v^2 - mu/r) r - (r.v) v) / mu
        period (Kepler's 3rd law) P   = 2 pi sqrt(a^3 / mu)

    Args:
        r, v: position and velocity RELATIVE to the central body.
        mu:   G * (M_central + m_body).

    Returns:
        (a [m], e, period [s] or None if the orbit is unbound).  For an
        unbound (parabolic/hyperbolic) orbit a is returned as +inf.
    """
    r_mag = float(np.hypot(*r))
    v2 = float(v @ v)
    eps = 0.5 * v2 - mu / r_mag
    e_vec = ((v2 - mu / r_mag) * r - float(r @ v) * v) / mu
    e = float(np.hypot(*e_vec))
    if eps >= 0.0:
        return math.inf, e, None
    a = -mu / (2.0 * eps)
    period = 2.0 * math.pi * math.sqrt(a ** 3 / mu)
    return a, e, period


# =============================================================================
# Launcher helpers
# =============================================================================

_MASS_RE = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)([a-z]*)$")


def parse_mass(text: str) -> float:
    """Parse a mass such as '5e24', '1 Mearth', '0.3 mjup', '2Msun' into kg.

    Units (case-insensitive): kg (default), Mmoon, Mearth/Me, Mjup/Mj,
    Msun/Ms.  Raises ValueError with a readable message on bad input.
    """
    t = text.strip().lower().replace(" ", "")
    m = _MASS_RE.match(t)
    if not m:
        raise ValueError("Mass: use a number and optional unit, e.g. 1 Mearth")
    value, unit = float(m.group(1)), m.group(2)
    if unit not in MASS_UNITS:
        raise ValueError(f"Unknown mass unit '{unit}'")
    kg = value * MASS_UNITS[unit]
    if not math.isfinite(kg) or kg < 0:
        raise ValueError("Mass must be zero or positive")
    return kg


def parse_speed(text: str) -> Optional[float]:
    """Parse the speed field.

    Returns None for 'drag' (or an empty field), meaning "the length of the
    mouse drag sets the speed".  Otherwise parses a number of km/s
    (e.g. '30', '42.1', '1e4') and returns m/s.
    """
    t = text.strip().lower()
    if t in ("", "drag", "d"):
        return None
    try:
        kms = float(t)
    except ValueError:
        raise ValueError("Speed: a number of km/s, or 'drag'") from None
    if not math.isfinite(kms) or kms < 0:
        raise ValueError("Speed must be zero or positive")
    if kms >= C_LIGHT / 1000:
        raise ValueError("Speed must be below light speed (299,792 km/s)")
    return kms * 1000.0


def drag_speed(length_px: float) -> float:
    """Launch speed [m/s] for a drag of `length_px` (at 100% UI scale).

    Logarithmic, so both gentle and absurd speeds are reachable with one
    gesture: every DRAG_PX_PER_DECADE pixels multiplies the speed by 10.
        100 px -> 10 km/s     200 px -> 100 km/s     300 px -> 1,000 km/s
        400 px -> 10,000 km/s, capped at DRAG_MAX_SPEED (0.1 c).
    """
    return min(10.0 ** (length_px / DRAG_PX_PER_DECADE) * 1000.0, DRAG_MAX_SPEED)


def short_mass(kg: float) -> str:
    """Compact mass text that parse_mass() reads back, e.g. '3.16 Msun'."""
    for unit, value in (("Msun", M_SUN), ("Mjup", M_JUPITER), ("Mearth", M_EARTH),
                        ("Mmoon", M_MOON)):
        if kg >= value * 0.9999:
            return f"{kg / value:.3g} {unit}"
    return f"{kg:.3g} kg"


def estimate_radius(mass: float) -> float:
    """Guess a physical radius [m] from a mass, via an assumed density.

    R = (3 m / (4 pi rho))^(1/3).  Below ~a Jupiter mass we assume rocky
    density (5000 kg/m^3, ~Earth's); above it, Sun-like 1410 kg/m^3 (gas
    giants and stars).  Earth-mass -> ~6,600 km; 1 Msun -> ~696,000 km.
    Only used for drawing and collision size, never for gravity.
    """
    rho = 5000.0 if mass < M_JUPITER else 1410.0
    return (3.0 * max(mass, 0.0) / (4.0 * math.pi * rho)) ** (1.0 / 3.0)


def predict_path(r0: np.ndarray, v0: np.ndarray, mu: float, central_radius: float,
                 max_points: int = PREVIEW_MAX_POINTS, max_r: float = math.inf
                 ) -> Tuple[List[Tuple[float, float]], bool]:
    """Quick trajectory preview of a test particle around ONE central body.

    This is a cheap, approximate look-ahead for aiming, not the real
    simulation: the other planets are ignored.  It uses leapfrog with an
    ADAPTIVE step, h = 0.02 * min(r/v, sqrt(r^3/mu)), i.e. 2% of the local
    crossing or orbital timescale, so a single pass covers both a slow
    drift at 1000 AU and a fast swing past the Sun.  (Varying h sacrifices
    exact energy conservation, which is fine for a preview.)  Pure Python
    floats are used because for one particle they beat numpy's overhead.

    Args:
        r0, v0:          position and velocity RELATIVE to the central body.
        mu:              G * (M_central + m_particle).
        central_radius:  stop if the path enters the central body.
        max_points:      maximum number of points to produce.
        max_r:           stop once the particle gets this far away.

    Returns:
        (list of (x, y) points relative to the central body, hit_central).
    """
    x, y = float(r0[0]), float(r0[1])
    vx, vy = float(v0[0]), float(v0[1])
    pts = [(x, y)]
    for _ in range(max_points):
        r = math.hypot(x, y)
        if r <= central_radius:
            return pts, True
        if r > max_r:
            break
        v = math.hypot(vx, vy) + 1e-9
        h = 0.02 * min(r / v, math.sqrt(r ** 3 / mu)) if mu > 0 else 0.02 * r / v
        k = -mu / r ** 3
        vx += 0.5 * h * k * x                      # half kick
        vy += 0.5 * h * k * y
        x += h * vx                                # drift
        y += h * vy
        r = math.hypot(x, y)
        k = -mu / r ** 3
        vx += 0.5 * h * k * x                      # half kick
        vy += 0.5 * h * k * y
        pts.append((x, y))
    return pts, False


# =============================================================================
# Formatting helpers
# =============================================================================

def format_distance(meters: float) -> str:
    """AU for large distances, km for small ones."""
    if not math.isfinite(meters):
        return "infinite"
    if abs(meters) >= 0.01 * AU:
        return f"{meters / AU:,.4g} AU"
    return f"{meters / 1000:,.0f} km"


def format_duration(seconds: float) -> str:
    """Compact human-readable duration: '15 min', '6 h', '5 d', '11.9 yr'."""
    s = abs(seconds)
    if s < 60:
        return f"{s:.3g} s"
    if s < 3600:
        return f"{s / 60:.3g} min"
    if s < DAY:
        return f"{s / 3600:.3g} h"
    if s < 2 * YEAR:
        return f"{s / DAY:.4g} d"
    return f"{s / YEAR:.4g} yr"


def format_rate(sim_seconds_per_second: float) -> str:
    """Time-warp rate, e.g. 'real time', '10 min/s', '10 d/s', '2 yr/s'."""
    s = sim_seconds_per_second
    if s < 1.5:
        return "real time"
    if s < 60:
        return f"{s:.3g} s/s"
    if s < 3600:
        return f"{s / 60:.3g} min/s"
    if s < DAY:
        return f"{s / 3600:.3g} h/s"
    if s < YEAR:
        return f"{s / DAY:.3g} d/s"
    return f"{s / YEAR:.3g} yr/s"


def format_mass(kg: float) -> str:
    """Mass in kg plus the most natural astronomical unit."""
    for unit, value in (("Msun", M_SUN), ("Mjup", M_JUPITER), ("Mearth", M_EARTH)):
        if kg >= 0.1 * value:
            return f"{kg:.4g} kg ({kg / value:.3g} {unit})"
    return f"{kg:.4g} kg"


def format_sim_date(t: float) -> str:
    """Calendar date for sim time t (seconds since J2000)."""
    try:
        return (J2000 + timedelta(seconds=t)).strftime("%Y-%m-%d %H:%M:%S")
    except (OverflowError, ValueError):
        # Python's datetime only covers years 1..9999.
        return f"year ~{2000 + t / YEAR:,.0f}"


# =============================================================================
# Camera: world (metres) <-> screen (pixels), linear or logarithmic
# =============================================================================

class Camera:
    """A 2-D camera with a centre point, a zoom level and two projections.

    LINEAR (default).  World y points UP, screen y points DOWN, hence the
    minus:
        screen_x = W/2 + (x - center_x) * scale
        screen_y = H/2 - (y - center_y) * scale

    LOGARITHMIC (section 8).  Directions from the centre are kept; a world
    distance r from the centre is drawn at r_screen = A log10(1 + r / r0),
    where A (pixels per decade) is chosen so `log_edge` fits the window.

    Attributes:
        center:    world point shown at the middle of the window [m].
        scale:     pixels per metre (linear view).
        follow:    index of the body the camera tracks, or None.
        log_mode:  True for the logarithmic view.
        log_r0:    the log view's inner scale [m].
        log_edge:  distance placed at the edge of the window in log view [m].
    """

    def __init__(self, scale: float):
        self.center = np.zeros(2)
        self.scale = scale
        self.follow: Optional[int] = 0
        self.log_mode = False
        self.log_r0 = LOG_R0_DEFAULT
        self.log_edge = LOG_EDGE_DEFAULT

    def log_px_per_decade(self, size: Tuple[int, int]) -> float:
        """A: screen pixels per factor-of-ten in distance (log view)."""
        return LOG_FIT_FRACTION * min(size) / math.log10(1.0 + self.log_edge / self.log_r0)

    def local_scale(self, size: Tuple[int, int]) -> float:
        """Pixels per metre right at the view centre.

        Linear view: just `scale`.  Log view: the slope of A log10(1 + r/r0)
        at r = 0, which is A / (r0 ln 10).  Used for panning and the HUD.
        """
        if self.log_mode:
            return self.log_px_per_decade(size) / (self.log_r0 * math.log(10.0))
        return self.scale

    def world_to_screen(self, pts, size: Tuple[int, int]) -> np.ndarray:
        """Transform an array of world points (..., 2) to screen pixels (..., 2)."""
        w, h = size
        pts = np.asarray(pts, dtype=float)
        dx = pts[..., 0] - self.center[0]
        dy = pts[..., 1] - self.center[1]
        if self.log_mode:
            A = self.log_px_per_decade(size)
            r = np.hypot(dx, dy)
            r_screen = A * np.log10(1.0 + r / self.log_r0)
            # Scale each offset by r_screen / r, so its direction is kept.
            # At r = 0 use the limit of that ratio, A / (r0 ln 10).
            factor = np.divide(r_screen, r,
                               out=np.full_like(r, A / (self.log_r0 * math.log(10.0))),
                               where=r > 0)
            dx, dy = dx * factor, dy * factor
        else:
            dx, dy = dx * self.scale, dy * self.scale
        return np.stack([w / 2 + dx, h / 2 - dy], axis=-1)

    def screen_to_world(self, sx: float, sy: float, size: Tuple[int, int]) -> np.ndarray:
        """Inverse transform for a single screen point."""
        w, h = size
        px, py = sx - w / 2, -(sy - h / 2)
        if self.log_mode:
            r_screen = math.hypot(px, py)
            if r_screen == 0:
                return self.center.copy()
            A = self.log_px_per_decade(size)
            # Invert r_screen = A log10(1 + r/r0):  r = r0 (10^(r_screen/A) - 1)
            r = self.log_r0 * (10.0 ** min(r_screen / A, 300.0) - 1.0)
            return self.center + np.array([px, py]) * (r / r_screen)
        return self.center + np.array([px, py]) / self.scale

    def zoom(self, factor: float, size: Tuple[int, int],
             anchor_px: Optional[Tuple[float, float]] = None,
             edge: bool = False) -> None:
        """Zoom in (factor > 1) or out (factor < 1).

        Linear view: multiply the scale, keeping `anchor_px` fixed on screen.
        Zooming "toward the cursor" means the world point under the mouse
        must stay under the mouse: we remember that world point, change the
        scale, then solve the screen transform for the new centre.

        Log view: zooming in shrinks r0 (more screen spent near the centre),
        or, with edge=True, pulls in the outer edge distance.
        """
        if self.log_mode:
            if edge:
                self.log_edge = min(LOG_EDGE_LIMITS[1], max(LOG_EDGE_LIMITS[0], self.log_edge / factor))
            else:
                self.log_r0 = min(LOG_R0_LIMITS[1], max(LOG_R0_LIMITS[0], self.log_r0 / factor))
            # Keep the edge comfortably outside the linear core.
            self.log_edge = max(self.log_edge, 5 * self.log_r0)
            return
        new_scale = min(MAX_SCALE, max(MIN_SCALE, self.scale * factor))
        if anchor_px is None:
            self.scale = new_scale
            return
        w, h = size
        anchor_world = self.screen_to_world(anchor_px[0], anchor_px[1], size)
        self.scale = new_scale
        self.center[0] = anchor_world[0] - (anchor_px[0] - w / 2) / self.scale
        self.center[1] = anchor_world[1] + (anchor_px[1] - h / 2) / self.scale

    def pan_pixels(self, dx: float, dy: float, size: Tuple[int, int]) -> None:
        """Move the view by a screen-space offset (as when dragging the map)."""
        s = self.local_scale(size)
        self.center[0] -= dx / s
        self.center[1] += dy / s


# =============================================================================
# The recording
# =============================================================================

@dataclass
class Snapshot:
    """One frame of the recording (section 12): everything needed to resume.

    The physics state (arrays) is enough to continue the simulation
    exactly; the rest is the app's bookkeeping at that moment.  Arrays that
    rarely change (masses, radii, launched flags) are shared between
    consecutive snapshots until they do change, to save memory.
    """
    t: float
    specs: Tuple[BodySpec, ...]
    names: Tuple[str, ...]
    m: np.ndarray
    pos: np.ndarray
    vel: np.ndarray
    R: np.ndarray
    launched: np.ndarray
    launch_count: int
    E0: float
    escaped: frozenset
    unbound_since: tuple
    keep: bool = False          # branch points survive tape thinning


# =============================================================================
# The application
# =============================================================================

def enable_hidpi() -> float:
    """Make the window sharp on high-DPI displays and return the UI scale.

    Why text was blurry: on Windows with display scaling above 100%
    (125% and 150% are common laptop defaults), an app that doesn't declare
    itself "DPI aware" is drawn at 100% and then stretched by Windows like a
    photo.  Every glyph gets smeared across neighbouring pixels.

    The fix is to declare DPI awareness BEFORE the window is created, so we
    get real physical pixels, and then draw text and UI elements bigger
    ourselves by the returned factor (1.0 at 100%, 1.5 at 150%, ...).  Text
    then stays the same apparent size but is rendered natively, so it's
    crisp.

    On other platforms this returns 1.0 (use --ui-scale to override).
    """
    if sys.platform != "win32":
        return 1.0
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)   # per-monitor (Win 8.1+)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()         # system-wide (Vista+)
        try:
            dpi = ctypes.windll.user32.GetDpiForSystem()      # Win 10 1607+
        except Exception:
            hdc = ctypes.windll.user32.GetDC(0)
            dpi = ctypes.windll.gdi32.GetDeviceCaps(hdc, 88)  # 88 = LOGPIXELSX
            ctypes.windll.user32.ReleaseDC(0, hdc)
        return max(1.0, dpi / 96.0)                           # 96 dpi = 100%
    except Exception:
        return 1.0


def make_font(size: int, bold: bool = False):
    """Prefer a monospace system font (numbers line up); fall back to default."""
    try:
        return pygame.font.SysFont(
            "dejavusansmono,consolas,menlo,liberationmono,couriernew,monospace",
            size, bold=bold)
    except Exception:
        return pygame.font.Font(None, size + 4)


HELP_LINES = [
    "CONTROLS",
    "",
    "Mouse wheel, PgUp/PgDn    zoom (log view: inner scale)",
    "Shift + wheel             log view: outer edge distance",
    "Left-drag, arrow keys     pan",
    "Left-click body           follow it + show orbit data",
    "Right-click, F            free camera",
    "0-9 / M                   follow Sun..Pluto / the Moon",
    "Tab, Shift+Tab            cycle followed body",
    "G                         logarithmic distance view",
    "Space                     pause / resume",
    ". ]  /  , [               faster / slower (to real time)",
    "hold Shift+.              fast-forward (speeds up)",
    "hold Shift+,              rewind",
    "Bottom bar                video controls; drag timeline",
    "R                         reverse time",
    "D, Shift+D                change integration step dt",
    "N                         launcher: fire your own object",
    "  drag length = speed, wheel while aiming = mass",
    "Delete / Shift+Delete     remove followed / all launched",
    "T / C                     toggle / clear trails",
    "L                         toggle labels",
    "S                         exaggerated / true-scale sizes",
    "Home                      reset camera",
    "Backspace                 reset to J2000",
    "H, F1                     close this help",
    "Esc, Q                    quit",
]


class SolarSystemApp:
    """Owns the window, the simulation, the camera and the main loop.

    Each frame does three things:
        handle_events()  - keyboard & mouse input
        update(dt)       - advance the physics by (warp * real elapsed time)
        draw()           - render background, trails, bodies and HUD

    The app keeps one list per body (specs, trails, ...) in the same order
    as the physics arrays.  Whenever a body is added or removed, both sides
    are updated together (see _launch() and _forget_body()).
    """

    def __init__(self, width: int = 1280, height: int = 800,
                 warp_seconds: Optional[float] = None,
                 ui_scale: Optional[float] = None, jit: bool = True):
        # DPI awareness must be declared before the window exists.
        auto_scale = enable_hidpi()
        self.ui = ui_scale if ui_scale else auto_scale
        pygame.init()
        pygame.display.set_caption("Newtonian Solar System Simulator")
        # Window size is given in "100%" units, so scale it like the UI, but
        # never larger than ~92% of the desktop.
        info = pygame.display.Info()
        desk_w = getattr(info, "current_w", 0) or 10 ** 5
        desk_h = getattr(info, "current_h", 0) or 10 ** 5
        win_w = int(min(width * self.ui, desk_w * 0.92))
        win_h = int(min(height * self.ui, desk_h * 0.92))
        self.screen = pygame.display.set_mode((win_w, win_h), pygame.RESIZABLE)
        # Text input (for the launcher fields) is switched on only while the
        # launcher is open, so ordinary key presses don't produce text.
        pygame.key.stop_text_input()
        self.clock = pygame.time.Clock()
        self.font = make_font(self.px(UI_FONT_SIZE))
        self.font_small = make_font(self.px(UI_FONT_SIZE_SMALL))
        self.pad = self.px(9)                  # panel padding
        self.draw_time = 0.004                 # smoothed seconds per frame spent drawing

        # Compile the physics kernels (section 13).  The first run takes a
        # few seconds, so say so on screen; numba caches the result.
        if jit and _numba is not None and not FAST.enabled:
            self.screen.fill(BACKGROUND)
            msg = self.font.render("Compiling the physics engine with numba "
                                   "(first run only, a few seconds)...", True, HUD_TEXT)
            self.screen.blit(msg, msg.get_rect(center=(win_w // 2, win_h // 2)))
            pygame.display.flip()
            pygame.event.pump()
        if not FAST.enabled:
            init_fast_physics(jit)
        print("Physics:", FAST.reason)

        # Body-follow hotkeys: 0 = Sun, 1..9 = Mercury..Pluto (skipping the
        # Moon).  Stored by NAME because indices shift when bodies merge.
        self.number_keys = {}
        planets = [s.name for s in SOLAR_SYSTEM if s.parent in (None, "Sun")]
        for k, name in enumerate(planets[:10]):
            self.number_keys[getattr(pygame, f"K_{k}")] = name

        # View / UI state.
        self.show_trails = True
        self.show_labels = True
        self.true_scale = False
        self.show_help = False
        self.paused = False
        self.direction = 1.0         # +1 forward in time, -1 backward
        self.warp_i = DEFAULT_WARP_INDEX
        if warp_seconds is not None:  # pick the closest preset to the request
            self.warp_i = min(range(len(WARP_LEVELS)),
                              key=lambda k: abs(math.log(WARP_LEVELS[k] / warp_seconds)))
        self.dt_i = DEFAULT_DT_INDEX

        # Mouse dragging state.
        self.drag_start: Optional[Tuple[int, int]] = None
        self.dragging = False
        self.mouse_px = (0, 0)

        # Launcher state (section 10).
        self.launcher_open = False
        self.launch_fields = {"mass": DEFAULT_LAUNCH_MASS, "speed": "drag"}
        self.launch_focus = "mass"
        self.launch_error = ""
        self.aim_start_world: Optional[np.ndarray] = None
        self.aim_mouse_px: Optional[Tuple[int, int]] = None
        self.launch_panel_rect = None
        self.launch_field_rects = {}
        # Video bar (section 12): button rects from the last layout.
        self.transport_rect = None
        self.transport = {}
        self._timeline_range = (0.0, 1.0)
        self._preview_key = None
        self._preview = None
        self._swallow_open_until = 0.0

        # Transient effects.
        self.toasts: List[Tuple[str, float]] = []      # (text, expiry time)
        self.flashes: List[Tuple[np.ndarray, float]] = []  # (world pos, start)

        # Render caches.
        self.starfield = None
        self.label_cache = {}
        self.glow_cache = {}

        self.camera = Camera(1.0)
        self.reset_simulation()
        self.reset_view()

    # ------------------------------------------------------------------ setup

    def px(self, value: float) -> int:
        """Convert a size designed for a 100%-scaled display into real pixels."""
        return max(1, int(round(value * self.ui)))

    def reset_simulation(self) -> None:
        """(Re)build the system at J2000 and clear all derived state."""
        self.specs: List[BodySpec] = list(SOLAR_SYSTEM)
        self._reindex()
        masses, pos, vel = build_initial_state(self.specs)
        self.sim = NBodySystem(masses, pos, vel, radii=[s.radius for s in self.specs])
        self.E0 = self.sim.total_energy()   # reference for the drift readout
        self.energy_drift = 0.0
        self.time_debt = 0.0                 # sim seconds owed to the warp
        self.achieved_rate = 0.0             # smoothed actual sim s per real s
        self.steps_last_frame = 0
        self.substeps_now = 1
        self.budget_hit = False
        self.launch_count = 0
        self.escaped = set()                 # (name, kind) already announced
        self.unbound_since = {}              # (name, kind) -> sim time first seen
        self.display_pos = self.sim.pos.copy()
        self.display_t = self.sim.t
        self.trail_params = {}               # name -> (sample interval, length)
        self._init_trails()
        self.screen_pos = np.zeros((self.sim.n, 2))
        self.screen_radius = np.zeros(self.sim.n)
        self.visible = np.ones(self.sim.n, dtype=bool)
        # The recording (section 12) starts with the initial state.
        self.tape: List[Snapshot] = []
        self.tape_times: List[float] = []
        self.shuttle = 0                     # +1 fast-forward, -1 rewind, 0 off
        self.shuttle_held = 0.0              # seconds the current shuttle has been held
        self.rewind_t = 0.0                  # continuous clock while rewinding
        self.mouse_hold: Optional[str] = None  # bar button held down
        self.scrubbing = False
        self._was_capped = False
        self._hist_len = 0
        self._record_snapshot(keep=True)

    def reset_view(self) -> None:
        """Follow the Sun and zoom so the inner planets fill the window."""
        w, h = self.screen.get_size()
        self.camera.scale = 0.45 * min(w, h) / (1.7 * AU)
        self.camera.log_r0 = LOG_R0_DEFAULT
        self.camera.log_edge = LOG_EDGE_DEFAULT
        self.camera.follow = self.index["Sun"]
        self.camera.center = self.sim.pos[self.camera.follow].copy()

    def _reindex(self) -> None:
        """Rebuild name->index lookups after bodies are added or removed.

        If a body's parent no longer exists (it was destroyed in a
        collision), the body is re-assigned to orbit the star.
        """
        self.n = len(self.specs)
        self.index = {s.name: i for i, s in enumerate(self.specs)}
        self._specs_version = getattr(self, "_specs_version", 0) + 1
        star = self.specs[0].name
        for k, s in enumerate(self.specs):
            if s.parent is not None and s.parent not in self.index:
                self.specs[k] = replace(s, parent=star)
        self.parent_idx: List[Optional[int]] = [
            None if s.parent is None else self.index[s.parent] for s in self.specs]
        self.launched_idx = [i for i, s in enumerate(self.specs) if s.launched]

    def _init_trails(self) -> None:
        """Set up a ring buffer of past positions for every body.

        Trails are sampled in SIMULATION time, not per frame, so their shape
        doesn't depend on the time warp.  Each body samples at an interval
        tied to its own orbital period: planets keep roughly one orbit's
        worth of points.  The Moon samples often enough to show the gentle
        wave it traces around Earth's path, and the Sun samples every 20
        days to reveal its loopy wobble around the barycentre (mostly
        driven by Jupiter - zoom right in on the Sun to see it).
        Launched objects are handled separately (_sample_launched_trails).
        """
        self.trails: List[deque] = []
        self.trail_interval: List[float] = []
        self.trail_last_t: List[float] = []
        sun_name = self.specs[0].name
        for i, s in enumerate(self.specs):
            if s.parent is None:
                interval, length = 20 * DAY, 800
            else:
                p = self.parent_idx[i]
                mu = G * (self.specs[p].mass + s.mass)
                period = 2 * math.pi * math.sqrt(s.a ** 3 / mu)
                if s.parent == sun_name:
                    interval = period / TRAIL_POINTS_PER_ORBIT
                    length = TRAIL_POINTS_PER_ORBIT
                else:  # a moon: ~36 samples per lunar month, ~14 months long
                    interval, length = period / 36, 36 * 14
            self.trail_params[s.name] = (interval, length)
            trail = deque(maxlen=length)
            trail.append(tuple(self.sim.pos[i]))
            self.trails.append(trail)
            self.trail_interval.append(interval)
            self.trail_last_t.append(self.sim.t)
        self._refresh_trail_gate()

    def _refresh_trail_gate(self) -> None:
        """Cheap global gate: after a check at time trail_last_check, nothing
        is due for trail_min_interval seconds - the time until the SOONEST
        body needs its next point.  Launched objects (interval = inf) don't
        take part; they are sampled by distance instead."""
        t = self.sim.t
        waits = [iv - abs(t - last) for iv, last in zip(self.trail_interval, self.trail_last_t)
                 if math.isfinite(iv)]
        self.trail_min_interval = max(0.0, min(waits)) if waits else math.inf
        self.trail_last_check = t

    def _sample_trails(self) -> None:
        """Append the current position of each body whose interval has elapsed."""
        t = self.sim.t
        for i in range(self.n):
            if abs(t - self.trail_last_t[i]) >= self.trail_interval[i]:
                self.trails[i].append((self.sim.pos[i, 0], self.sim.pos[i, 1]))
                self.trail_last_t[i] = t
        self._refresh_trail_gate()

    def _sample_launched_trails(self) -> None:
        """Geometric trail sampling for launched objects (see the constants)."""
        sun = self.sim.pos[0]
        for i in self.launched_idx:
            x, y = self.sim.pos[i]
            lx, ly = self.trails[i][-1]
            moved = math.hypot(x - lx, y - ly)
            r_sun = math.hypot(x - sun[0], y - sun[1])
            if moved > max(LAUNCH_TRAIL_FRACTION * r_sun, LAUNCH_TRAIL_MIN_STEP):
                self.trails[i].append((x, y))

    def clear_trails(self) -> None:
        for i, trail in enumerate(self.trails):
            trail.clear()
            trail.append(tuple(self.sim.pos[i]))
            self.trail_last_t[i] = self.sim.t

    def _toast(self, text: str, seconds: float = 4.0) -> None:
        """Show a short message at the bottom of the screen."""
        self.toasts.append((text, time.monotonic() + seconds))
        self.toasts = self.toasts[-4:]

    # ------------------------------------------------- adding & removing bodies

    def _forget_body(self, removed: int) -> None:
        """Drop all per-body bookkeeping for an index the physics just deleted."""
        del self.specs[removed]
        del self.trails[removed]
        del self.trail_interval[removed]
        del self.trail_last_t[removed]
        f = self.camera.follow
        if f is not None:
            if f == removed:
                self.camera.follow = None
            elif f > removed:
                self.camera.follow = f - 1
        self._reindex()
        self._refresh_trail_gate()

    def _handle_merge(self, survivor: int, removed: int) -> None:
        """Sync the app after the physics merged two bodies."""
        survivor_before = survivor if survivor < removed else survivor + 1
        gone, keep = self.specs[removed], self.specs[survivor_before]
        gone_name, keep_name = gone.name, keep.name
        if not gone.launched:
            message = f"{gone_name} was DESTROYED by {keep_name}!"
        elif not keep.launched:
            message = f"{gone_name} crashed into {keep_name} and was absorbed"
        else:
            message = f"{gone_name} and {keep_name} collided and merged"
        followed_gone = self.camera.follow == removed
        self._forget_body(removed)
        self.specs[survivor] = replace(self.specs[survivor],
                                       mass=float(self.sim.m[survivor]),
                                       radius=float(self.sim.R[survivor]))
        self._specs_version += 1
        if followed_gone:
            self.camera.follow = survivor     # keep watching the wreckage
        self.flashes.append((self.sim.pos[survivor].copy(), time.monotonic()))
        # An inelastic merger turns kinetic energy into (unmodelled) heat,
        # so the energy-conservation readout needs a new reference.
        self.E0 = self.sim.total_energy()
        self._toast(message)

    def _check_escapes(self) -> None:
        """Announce bodies that have been knocked loose from their parent.

        A body is bound to another only while their two-body orbital energy
        eps = v^2/2 - mu/r is negative (section 10).  Two tests are used:

          1. Bound to its PARENT (the Sun, or Earth for the Moon)?
          2. Bound to the REST OF THE SYSTEM, treated as one point mass at
             its centre of mass?

        Both are needed.  A heavy intruder can yank the Sun so hard that
        Neptune is no longer bound to the Sun, yet it is still held by the
        Sun + intruder pair (test 2 says bound): that's "torn away from the
        Sun", not "leaving".  Conversely Earth can look unbound from a
        distant centre of mass while plainly orbiting the Sun (test 1 says
        bound).  A body only counts as leaving the system if BOTH say
        unbound.

        A close encounter can make a body look unbound for a moment, so a
        state must persist for ESCAPE_CONFIRM_TIME of simulated time before
        it is announced.  Each body/state is announced once.
        """
        t = self.sim.t
        m_total = float(self.sim.m.sum())
        p_total = self.sim.m[:, None] * self.sim.pos
        v_total = self.sim.m[:, None] * self.sim.vel
        p_sum, v_sum = p_total.sum(axis=0), v_total.sum(axis=0)
        seen_now = set()
        for i, s in enumerate(self.specs):
            p = self.parent_idx[i]
            if p is None or s.launched:
                continue
            m_i = float(self.sim.m[i])
            # Test 1: two-body energy with the parent.
            r = self.sim.pos[i] - self.sim.pos[p]
            v = self.sim.vel[i] - self.sim.vel[p]
            mu = G * (float(self.sim.m[p]) + m_i)
            unbound_parent = 0.5 * float(v @ v) - mu / max(float(np.hypot(*r)), 1.0) > 0
            if not unbound_parent:
                continue
            # Test 2: energy relative to everything else, lumped at its COM.
            m_rest = m_total - m_i
            com_r = (p_sum - p_total[i]) / m_rest
            com_v = (v_sum - v_total[i]) / m_rest
            r2 = self.sim.pos[i] - com_r
            v2 = self.sim.vel[i] - com_v
            unbound_all = (0.5 * float(v2 @ v2)
                           - G * (m_rest + m_i) / max(float(np.hypot(*r2)), 1.0)) > 0
            parent = self.specs[p]
            if parent.parent is not None:          # a moon leaving its planet
                key, msg = (s.name, "torn"), f"{s.name} was ripped away from {parent.name}!"
            elif unbound_all:
                key, msg = (s.name, "out"), f"{s.name} has been flung out of the solar system!"
            else:
                key, msg = (s.name, "torn"), f"{s.name} was torn away from the {parent.name}!"
            seen_now.add(key)
            since = self.unbound_since.setdefault(key, t)
            if key not in self.escaped and abs(t - since) >= ESCAPE_CONFIRM_TIME:
                self.escaped.add(key)
                self._toast(msg, 6)
        # Forget timers for bodies that are bound again.
        for key in list(self.unbound_since):
            if key not in seen_now:
                del self.unbound_since[key]

    def _remove_launched(self, which: Optional[int] = None) -> None:
        """Delete one launched object (by index) or, with None, all of them."""
        targets = [which] if which is not None else list(self.launched_idx)
        targets = [i for i in targets if self.specs[i].launched]
        if not targets:
            return
        self._before_change()
        for i in sorted(targets, reverse=True):   # high indices first
            self.sim.remove_body(i)
            self._forget_body(i)
        self.E0 = self.sim.total_energy()
        self._after_change()

    def _aim_solution(self) -> Tuple[float, float, np.ndarray, bool]:
        """Work out what would be launched right now.

        Combines the mass field, the speed field and the current drag:

          * speed field 'drag' (default): the drag LENGTH sets the speed on a
            log scale (see drag_speed); a click without dragging drops the
            object at rest relative to the Sun, so it simply falls inward.
          * speed field is a number: that speed is used, the drag only sets
            the direction, and a click without dragging fires at the Sun.

        Returns:
            (mass [kg], speed [m/s] relative to the Sun, unit direction in
            the world frame, whether a drag is in progress).
        Raises ValueError (with a readable message) for bad field text.
        """
        mass = parse_mass(self.launch_fields["mass"])
        fixed_speed = parse_speed(self.launch_fields["speed"])
        direction, length_px = self._aim_drag()
        dragging = direction is not None
        if direction is None:
            to_sun = self.sim.pos[0] - self.aim_start_world
            n = math.hypot(*to_sun)
            direction = to_sun / n if n > 0 else np.array([1.0, 0.0])
        if fixed_speed is not None:
            speed = fixed_speed
        else:
            speed = drag_speed(length_px / self.ui) if dragging else 0.0
        return mass, speed, direction, dragging

    def _launch(self) -> None:
        """Create a new body from the launcher fields and the aim gesture."""
        try:
            mass, speed, direction, _ = self._aim_solution()
        except ValueError as exc:
            self.launch_error = str(exc)
            return
        self.launch_error = ""
        self._before_change()
        start = self.aim_start_world.copy()
        sun_pos, sun_vel = self.sim.pos[0], self.sim.vel[0]
        velocity = sun_vel + speed * direction     # speed is relative to the Sun
        radius = estimate_radius(mass)
        self.launch_count += 1
        name = f"Object {self.launch_count}"
        color = LAUNCH_COLORS[(self.launch_count - 1) % len(LAUNCH_COLORS)]

        self.sim.add_body(mass, start, velocity, radius, launched=True)
        self.specs.append(BodySpec(name, mass, radius, color,
                                   parent=self.specs[0].name, launched=True))
        self.trails.append(deque([tuple(start)], maxlen=LAUNCH_TRAIL_LENGTH))
        self.trail_interval.append(math.inf)
        self.trail_last_t.append(self.sim.t)
        self.trail_params[name] = (math.inf, LAUNCH_TRAIL_LENGTH)
        self._reindex()
        # A new body brings its own kinetic and potential energy, so the
        # conservation readout gets a fresh reference.
        self.E0 = self.sim.total_energy()
        self._after_change()
        self._toast(f"Launched {name}: {short_mass(mass)} at {speed / 1000:,.4g} km/s, "
                    f"{format_distance(math.hypot(*(start - sun_pos)))} from the Sun")

    def _aim_drag(self) -> Tuple[Optional[np.ndarray], float]:
        """The current aim drag: (unit vector in the world frame, length in px).

        The direction is None when there is no meaningful drag yet.

        The drag is measured on screen, but in the log view a screen
        direction is not the same as a world direction away from the centre
        (distances are squashed radially).  So we convert the drag through
        the LOCAL map: step one pixel along the drag from the start point,
        map that back to the world, and take the world-space direction.
        The object therefore leaves the start point along the arrow you
        drew, in either view.
        """
        if self.aim_start_world is None or self.aim_mouse_px is None:
            return None, 0.0
        size = self.screen.get_size()
        s_px = self.camera.world_to_screen(self.aim_start_world, size)
        d = np.array(self.aim_mouse_px, dtype=float) - s_px
        length = math.hypot(*d)
        if length < 6 * self.ui:
            return None, length
        u = d / length
        p2 = self.camera.screen_to_world(s_px[0] + u[0], s_px[1] + u[1], size)
        wd = p2 - self.aim_start_world
        n = math.hypot(*wd)
        return (wd / n if n > 0 else None), length

    def _nudge_mass(self, notches: float) -> None:
        """Mouse wheel while aiming: multiply the mass by 10^0.5 per notch."""
        try:
            mass = parse_mass(self.launch_fields["mass"])
        except ValueError:
            mass = M_EARTH
        if mass <= 0:
            mass = MASS_LIMITS[0]
        mass = min(MASS_LIMITS[1], max(MASS_LIMITS[0], mass * MASS_WHEEL_FACTOR ** notches))
        self.launch_fields["mass"] = short_mass(mass)
        self.launch_error = ""

    # --------------------------------------------------------- the recording

    def _frozen_specs(self) -> Tuple[Tuple[BodySpec, ...], Tuple[str, ...]]:
        """Immutable copies of the body list, reused until the list changes."""
        if getattr(self, "_frozen_version", None) != self._specs_version:
            self._frozen = (tuple(self.specs), tuple(s.name for s in self.specs))
            self._frozen_version = self._specs_version
        return self._frozen

    def _record_snapshot(self, keep: bool = False) -> None:
        """Append the current state to the recording (section 12)."""
        specs, names = self._frozen_specs()
        sim = self.sim
        prev = self.tape[-1] if self.tape else None

        def shared(arr, old):
            # Re-use the previous snapshot's array if nothing changed.
            return old if old is not None and np.array_equal(arr, old) else arr.copy()

        snap = Snapshot(
            t=sim.t, specs=specs, names=names,
            m=shared(sim.m, prev.m if prev else None),
            pos=sim.pos.copy(), vel=sim.vel.copy(),
            R=shared(sim.R, prev.R if prev else None),
            launched=shared(sim.launched, prev.launched if prev else None),
            launch_count=self.launch_count, E0=self.E0,
            escaped=frozenset(self.escaped),
            unbound_since=tuple(self.unbound_since.items()), keep=keep)
        self.tape.append(snap)
        self.tape_times.append(sim.t)
        if len(self.tape) > TAPE_MAX_SNAPSHOTS:
            self._thin_tape()

    def _thin_tape(self) -> None:
        """Halve the time resolution of the oldest 3/4 of the recording.

        Keeps the first snapshot, every branch point (launch, deletion), and
        the most recent quarter at full resolution.
        """
        n = len(self.tape)
        cut = int(n * 0.75)
        keep_idx = ([0] + [j for j in range(1, cut) if j % 2 == 0 or self.tape[j].keep]
                    + list(range(cut, n)))
        self.tape = [self.tape[j] for j in keep_idx]
        self.tape_times = [self.tape_times[j] for j in keep_idx]

    def _truncate_future(self) -> None:
        """Forget recorded moments after the current one (the timeline branched)."""
        k = bisect.bisect_right(self.tape_times, self.sim.t)
        del self.tape[k:]
        del self.tape_times[k:]

    def _before_change(self) -> None:
        """Call before the user changes history (launch, delete).

        The old future is discarded and the moment just before the change
        is saved, so it can be revisited.
        """
        self._truncate_future()
        self._record_snapshot(keep=True)

    def _after_change(self) -> None:
        """Call after the change: save the new state at the same instant, so
        scrubbing to this moment shows the state right after the change."""
        self._record_snapshot(keep=True)

    def _name_index(self, names: Tuple[str, ...]) -> dict:
        """name -> index for a snapshot's body list (cached per list)."""
        cache = self.__dict__.setdefault("_name_index_cache", {})
        idx = cache.get(names)
        if idx is None:
            if len(cache) > 256:
                cache.clear()
            idx = cache[names] = {name: i for i, name in enumerate(names)}
        return idx

    def _restore(self, k: int) -> None:
        """Make snapshot k the live state (like seeking in a video).

        The physics is rebuilt from the snapshot's arrays.  Because the
        integrator is deterministic, playing on from here reproduces the
        recorded future exactly, so later snapshots stay valid until the
        user changes something (a launch, a deletion, a new dt).
        """
        snap = self.tape[k]
        follow_name = (self.specs[self.camera.follow].name
                       if self.camera.follow is not None else None)
        self.sim = NBodySystem(snap.m, snap.pos, snap.vel, radii=snap.R)
        self.sim.launched = snap.launched.copy()
        self.sim.t = snap.t
        self.specs = list(snap.specs)
        self._reindex()
        self._hist_len = 0                      # buffered history is from before the seek
        self.launch_count = snap.launch_count
        self.E0 = snap.E0
        self.escaped = set(snap.escaped)
        self.unbound_since = dict(snap.unbound_since)
        self.time_debt = 0.0
        self.direction = 1.0
        self.display_t = snap.t
        self.display_pos = self.sim.pos.copy()
        self.energy_drift = (self.sim.total_energy() - self.E0) / abs(self.E0)
        self.aim_start_world = None
        if follow_name is not None:
            self.camera.follow = self.index.get(follow_name)
            if self.camera.follow is not None:
                self.camera.center = self.display_pos[self.camera.follow].copy()
        self._rebuild_trails(k)

    def _rebuild_trails(self, k: int) -> None:
        """Recreate every body's trail from the recording up to snapshot k.

        Each body's trail normally spans a fixed stretch of time (about one
        orbit); we collect that body's recorded positions over that stretch,
        thinning them to fit its trail length.  Snapshots are 2 days apart,
        so the rebuilt part is a little coarser than a live trail (the Moon
        most visibly); new trail points are full resolution again.
        """
        t_now = self.tape_times[k]
        self.trails, self.trail_interval, self.trail_last_t = [], [], []
        for i, s in enumerate(self.specs):
            interval, length = self.trail_params.get(s.name, (5 * DAY, TRAIL_POINTS_PER_ORBIT))
            if math.isfinite(interval):
                start = bisect.bisect_left(self.tape_times, t_now - interval * length, 0, k + 1)
            else:                                   # launched: its whole history
                start = 0
            stride = max(1, math.ceil((k - start + 1) / length))
            trail = deque(maxlen=length)
            for j in range(start, k + 1, stride):
                snap = self.tape[j]
                idx = self._name_index(snap.names).get(s.name)
                if idx is not None:
                    trail.append((float(snap.pos[idx, 0]), float(snap.pos[idx, 1])))
            trail.append((float(self.sim.pos[i, 0]), float(self.sim.pos[i, 1])))
            self.trails.append(trail)
            self.trail_interval.append(interval)
            self.trail_last_t.append(t_now)
        self._refresh_trail_gate()

    def _jump_to(self, t_target: float) -> None:
        """Seek to the last recorded moment at or before t_target."""
        if not self.tape:
            return
        k = max(0, bisect.bisect_right(self.tape_times, t_target) - 1)
        self._restore(k)

    def _shuttle_rate(self) -> float:
        """Current fast-forward / rewind speed [simulated s per real s].

        Starts at several times the normal playback speed and doubles every
        SHUTTLE_DOUBLING seconds the control is held - hold briefly for a
        gentle speed-up, keep holding to race through decades.
        """
        start = max(SHUTTLE_START_FACTOR * WARP_LEVELS[self.warp_i], SHUTTLE_MIN_RATE)
        return min(start * 2.0 ** (self.shuttle_held / SHUTTLE_DOUBLING), SHUTTLE_MAX_RATE)

    def _update_shuttle_input(self) -> None:
        """Fast-forward / rewind are active exactly while their control is held.

        Keyboard: Shift + .  (">") and Shift + ,  ("<").  Mouse: pressing and
        holding the >>| or |<< button on the bar.  While aiming a launch
        the keyboard shortcuts are ignored.
        """
        keys = pygame.key.get_pressed()
        shift = bool(pygame.key.get_mods() & pygame.KMOD_SHIFT)
        aiming = self.launcher_open and self.aim_start_world is not None
        fwd = (shift and keys[pygame.K_PERIOD] and not aiming) or self.mouse_hold == "fwd"
        back = (shift and keys[pygame.K_COMMA] and not aiming) or self.mouse_hold == "back"
        mode = 1 if fwd and not back else (-1 if back and not fwd else 0)
        if mode != self.shuttle:
            if self.shuttle == -1:
                self._end_rewind()
            self.shuttle = mode
            self.shuttle_held = 0.0
            if mode == 1 and self.direction < 0:
                self.direction = 1.0             # fast-forward always goes forward
                self.time_debt = 0.0
            if mode == -1:
                self.rewind_t = self.display_t

    def _rewind_frame(self, frame_dt: float) -> None:
        """Play the recording backwards smoothly (one frame of rewinding).

        A continuous rewind clock moves back at the shuttle speed.  The
        nearest earlier snapshot is loaded when it changes, and positions in
        between two snapshots are interpolated linearly, so the picture
        glides instead of stepping 2 days at a time.  Rewinding uses only
        the recording - no physics - so it is never CPU-limited.
        """
        if not self.tape_times:
            return
        self.rewind_t = max(self.tape_times[0],
                            self.rewind_t - self._shuttle_rate() * frame_dt)
        k = max(0, bisect.bisect_right(self.tape_times, self.rewind_t) - 1)
        if self.tape_times[k] != self.sim.t or self.time_debt:
            self._restore(k)
        # Smooth in-between positions (only if the same bodies exist in both).
        self.display_t = self.rewind_t
        self.display_pos = self.sim.pos.copy()
        if k + 1 < len(self.tape) and self.tape[k + 1].names == self.tape[k].names:
            t0, t1 = self.tape_times[k], self.tape_times[k + 1]
            if t1 > t0:
                f = (self.rewind_t - t0) / (t1 - t0)
                self.display_pos = (1 - f) * self.tape[k].pos + f * self.tape[k + 1].pos

    def _end_rewind(self) -> None:
        """Stop rewinding and continue from exactly where the picture is.

        The loaded snapshot lies up to SNAPSHOT_INTERVAL before the moment on
        screen; that small gap is owed as time debt, so the next update
        simulates forward to it (a few dozen steps) with no visible jump.
        """
        self.time_debt = max(0.0, self.rewind_t - self.sim.t)

    # ------------------------------------------------------------------ input

    def handle_events(self) -> bool:
        """Process the event queue.  Returns False when the app should quit."""
        size = self.screen.get_size()
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                return False

            elif ev.type == pygame.KEYDOWN:
                if self.launcher_open:
                    self._handle_launcher_key(ev)
                elif not self._handle_key(ev):
                    return False

            elif ev.type == pygame.TEXTINPUT:
                if self.launcher_open:
                    # The 'n' that opened the launcher must not be typed in.
                    # Depending on the platform its text event arrives in the
                    # same batch or a frame later, so the guard is time-based.
                    if time.monotonic() < self._swallow_open_until:
                        self._swallow_open_until = 0.0
                        if ev.text.lower() == "n":
                            continue
                    self._type_text(ev.text)

            elif ev.type == pygame.MOUSEWHEEL:
                if self.launcher_open and self.aim_start_world is not None:
                    self._nudge_mass(ev.y)        # while aiming, the wheel sets mass
                    continue
                factor = ZOOM_STEP ** ev.y
                edge = bool(pygame.key.get_mods() & pygame.KMOD_SHIFT)
                # When following a body, zoom about it (screen centre);
                # otherwise zoom toward whatever is under the cursor.
                anchor = None if self.camera.follow is not None else pygame.mouse.get_pos()
                self.camera.zoom(factor, size, anchor, edge=edge)

            elif ev.type == pygame.MOUSEBUTTONDOWN:
                # The video bar takes clicks before anything else.
                if (ev.button == 1 and self.transport_rect is not None
                        and self.transport_rect.collidepoint(ev.pos)):
                    self._transport_click(ev.pos)
                elif self.launcher_open:
                    self._launcher_mouse_down(ev)
                elif ev.button == 1:
                    self.drag_start = ev.pos
                    self.dragging = False
                elif ev.button == 3:
                    self.camera.follow = None

            elif ev.type == pygame.MOUSEMOTION:
                self.mouse_px = ev.pos
                if self.scrubbing:
                    self._scrub_to(ev.pos[0])
                elif self.launcher_open:
                    if self.aim_start_world is not None:
                        self.aim_mouse_px = ev.pos
                elif self.drag_start is not None:
                    if not self.dragging:
                        dx = ev.pos[0] - self.drag_start[0]
                        dy = ev.pos[1] - self.drag_start[1]
                        # A few pixels of slop so a click isn't mistaken for a drag.
                        if dx * dx + dy * dy > 16:
                            self.dragging = True
                            self.camera.follow = None
                    if self.dragging:
                        self.camera.pan_pixels(*ev.rel, size)

            elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
                if self.mouse_hold is not None:
                    self.mouse_hold = None
                elif self.scrubbing:
                    self.scrubbing = False
                elif self.launcher_open:
                    if self.aim_start_world is not None:
                        self.aim_mouse_px = ev.pos
                        self._launch()
                        self.aim_start_world = None
                        self.aim_mouse_px = None
                elif self.drag_start is not None and not self.dragging:
                    self._select_at(ev.pos)
                self.drag_start = None
                self.dragging = False
        return True

    def _handle_key(self, ev) -> bool:
        """Keyboard shortcuts (see HELP_LINES).  Returns False to quit."""
        k = ev.key
        shift = bool(ev.mod & pygame.KMOD_SHIFT)
        if k in (pygame.K_ESCAPE, pygame.K_q):
            if self.show_help and k == pygame.K_ESCAPE:
                self.show_help = False      # Esc first closes the help
            else:
                return False
        elif k == pygame.K_SPACE:
            self.paused = not self.paused
        elif k in (pygame.K_PERIOD, pygame.K_COMMA) and shift:
            pass        # held Shift+. / Shift+, = fast-forward / rewind (see update)
        elif k in (pygame.K_PERIOD, pygame.K_RIGHTBRACKET, pygame.K_EQUALS, pygame.K_KP_PLUS):
            self.warp_i = min(len(WARP_LEVELS) - 1, self.warp_i + 1)
        elif k in (pygame.K_COMMA, pygame.K_LEFTBRACKET, pygame.K_MINUS, pygame.K_KP_MINUS):
            self.warp_i = max(0, self.warp_i - 1)
        elif k == pygame.K_r:
            self._reverse_time()
        elif k == pygame.K_d:
            self.dt_i = (self.dt_i + (-1 if shift else 1)) % len(DT_LEVELS)
            # A different step gives a (slightly) different future, so the
            # recorded future no longer matches what will happen.
            self._truncate_future()
        elif k == pygame.K_g:
            self.camera.log_mode = not self.camera.log_mode
            self._toast("Logarithmic view: wheel = inner scale, Shift+wheel = outer edge"
                        if self.camera.log_mode else "Linear view")
        elif k == pygame.K_n:
            self._open_launc-her()
        elif k == pygame.K_DELETE:
            if shift:
                self._remove_launched(None)
            elif self.camera.follow is not None and self.specs[self.camera.follow].launched:
                self._remove_launched(self.camera.follow)
        elif k == pygame.K_t:
            self.show_trails = not self.show_trails
        elif k == pygame.K_c:
            self.clear_trails()
        elif k == pygame.K_l:
            self.show_labels = not self.show_labels
        elif k == pygame.K_s:
            self.true_scale = not self.true_scale
        elif k in (pygame.K_h, pygame.K_F1):
            self.show_help = not self.show_help
        elif k == pygame.K_f:
            self.camera.follow = None
        elif k == pygame.K_HOME:
            self.reset_view()
        elif k == pygame.K_BACKSPACE:
            self.reset_simulation()
            self.reset_view()
        elif k == pygame.K_TAB:
            cur = self.camera.follow if self.camera.follow is not None else 0
            self.camera.follow = (cur + (-1 if shift else 1)) % self.n
        elif k == pygame.K_m and "Moon" in self.index:
            self.camera.follow = self.index["Moon"]
        elif k in self.number_keys and self.number_keys[k] in self.index:
            self.camera.follow = self.index[self.number_keys[k]]
        return True

    def _reverse_time(self) -> None:
        """Flip the arrow of time without a visible jump (section 9).

        The display currently shows time t + dir * debt.  We complete the
        partial step of size h (now at t + dir*h) and set the debt to
        h - debt; going the other way from there lands on exactly the same
        displayed moment:  (t + dir*h) - dir*(h - debt) = t + dir*debt.
        """
        h, _ = self._current_piece()
        if 0 < self.time_debt < h:
            self._step_piece(self.direction * h)
            self.time_debt = h - self.time_debt
        else:
            self.time_debt = 0.0
        self.direction = -self.direction

    # ------------------------------------------------------- launcher input

    def _open_launcher(self) -> None:
        self.launcher_open = True
        self.launch_error = ""
        self._swallow_open_until = time.monotonic() + 0.3
        pygame.key.start_text_input()

    def _close_launcher(self) -> None:
        self.launcher_open = False
        self.launch_panel_rect = None
        self.aim_start_world = None
        self.aim_mouse_px = None
        pygame.key.stop_text_input()

    def _handle_launcher_key(self, ev) -> None:
        """While the launcher is open, keys edit its fields.

        Printable characters arrive separately as TEXTINPUT events (which
        respects keyboard layouts); here we only handle editing keys.
        """
        k = ev.key
        if k == pygame.K_ESCAPE:
            if self.aim_start_world is not None:
                self.aim_start_world = None      # first Esc cancels an aim
            else:
                self._close_launcher()
        elif k in (pygame.K_TAB, pygame.K_RETURN):
            self.launch_focus = "speed" if self.launch_focus == "mass" else "mass"
        elif k == pygame.K_BACKSPACE:
            f = self.launch_focus
            self.launch_fields[f] = self.launch_fields[f][:-1]
            self.launch_error = ""

    def _type_text(self, text: str) -> None:
        allowed = "".join(ch for ch in text if ch.isalnum() or ch in ".+- ")
        f = self.launch_focus
        self.launch_fields[f] = (self.launch_fields[f] + allowed)[:24]
        self.launch_error = ""

    def _launcher_mouse_down(self, ev) -> None:
        size = self.screen.get_size()
        if ev.button == 3:
            self.aim_start_world = None          # right-click cancels the aim
            return
        if ev.button != 1:
            return
        if self.launch_panel_rect is not None and self.launch_panel_rect.collidepoint(ev.pos):
            for name, rect in self.launch_field_rects.items():
                if rect.collidepoint(ev.pos):
                    self.launch_focus = name
            return
        self.aim_start_world = self.camera.screen_to_world(ev.pos[0], ev.pos[1], size)
        self.aim_mouse_px = ev.pos

    # ------------------------------------------------------------- picking

    def _select_at(self, pos: Tuple[int, int]) -> None:
        """Follow the visible body nearest to a click, if one is close enough."""
        best, best_d = None, float("inf")
        for i in range(min(self.n, len(self.screen_pos))):
            if not self.visible[i]:
                continue
            d = math.hypot(self.screen_pos[i, 0] - pos[0], self.screen_pos[i, 1] - pos[1])
            if d <= max(12.0 * self.ui, self.screen_radius[i] + 6 * self.ui) and d < best_d:
                best, best_d = i, d
        if best is not None:
            self.camera.follow = best

    def _continuous_input(self, frame_dt: float) -> None:
        """Held keys: arrow-key panning and PgUp/PgDn zooming."""
        keys = pygame.key.get_pressed()
        size = self.screen.get_size()
        speed = 500 * frame_dt  # pixels per frame
        dx = (keys[pygame.K_LEFT] - keys[pygame.K_RIGHT]) * speed
        dy = (keys[pygame.K_UP] - keys[pygame.K_DOWN]) * speed
        if dx or dy:
            self.camera.follow = None
            self.camera.pan_pixels(dx, dy, size)
        z = keys[pygame.K_PAGEUP] - keys[pygame.K_PAGEDOWN]
        if z:
            self.camera.zoom(2.5 ** (z * frame_dt), size)

    # ----------------------------------------------------------------- update

    def _current_piece(self) -> Tuple[float, int]:
        """Size of the next physics step: dt, or dt/n during a close encounter.

        Returns (step size h > 0 in seconds, number of sub-steps n).
        """
        dt = DT_LEVELS[self.dt_i]
        n = self.sim.substeps_for(self.direction * dt)
        return dt / n, n

    def _step_piece(self, signed_h: float) -> None:
        """One physics step plus everything that must follow it immediately:
        handling a collision and recording trail points.  During a close
        encounter this runs once per SUB-step, so a fast object's trail shows
        the real bend of the flyby instead of one straight hour-long line."""
        event = self.sim.step(signed_h)
        if event is not None:
            self._handle_merge(*event)
        if abs(self.sim.t - self.trail_last_check) >= self.trail_min_interval:
            self._sample_trails()
        if self.launched_idx:
            self._sample_launched_trails()
        # Recording: forward in time, add a snapshot every SNAPSHOT_INTERVAL
        # past the end of the tape (while replaying inside the tape, the
        # recorded future is still valid, so nothing is added).  Backward in
        # time, drop recorded moments we pass: collisions can't be undone,
        # so running time backwards doesn't retrace them exactly.
        if signed_h > 0:
            if not self.tape_times or self.sim.t >= self.tape_times[-1] + SNAPSHOT_INTERVAL:
                self._record_snapshot()
        else:
            while self.tape_times and self.tape_times[-1] > self.sim.t:
                self.tape.pop()
                self.tape_times.pop()

    def _advance_numpy(self, start: float, budget: float) -> int:
        """Pay the time debt one piece at a time with the numpy engine.

        Normally each piece is a full dt; during a close encounter with a
        launched object it is dt/n (section 11).  Re-evaluating n before
        every piece means fine steps are used exactly while they are needed.
        """
        steps = 0
        while True:
            h, n = self._current_piece()
            if self.time_debt < h:
                break
            self._step_piece(self.direction * h)
            self.time_debt -= h
            steps += 1
            self.substeps_now = max(self.substeps_now, n)
            if time.perf_counter() - start > budget:
                self.time_debt = 0.0
                self.budget_hit = True
                break
        return steps

    def _advance_compiled(self, start: float, budget: float) -> int:
        """Pay the time debt with the compiled kernel, many steps per call.

        Same stepping rule and same results as _advance_numpy, but Python
        only gets involved when it must:
          * a recording snapshot is due (every 2 simulated days),
          * a collision is about to happen (merging bodies is Python's job),
          * the history buffer is full, or the frame's time budget is used.
        Trails are drawn from the history buffer once per frame
        (_flush_history) instead of being sampled after every step.
        """
        sim = self.sim
        dt = self.direction * DT_LEVELS[self.dt_i]
        steps = 0
        chunk = getattr(self, "_chunk", 256)
        while True:
            self._ensure_history(sim.n)
            room = HISTORY_CAPACITY - self._hist_len
            if room <= 0:
                self._flush_history()
                room = HISTORY_CAPACITY
            if self.direction > 0:
                t_snap = (self.tape_times[-1] + SNAPSHOT_INTERVAL) if self.tape_times else -math.inf
            else:
                t_snap = math.inf
            call_start = time.perf_counter()
            k, t, debt, status, h, nsub = _k_run(
                sim.pos, sim.vel, sim.acc, sim.gm, sim.m, sim.R, sim.launched,
                sim.t, dt, self.time_debt, t_snap, min(chunk, room),
                SUBSTEP_ETA, MAX_SUBSTEPS, self._hist_t, self._hist_pos,
                self._hist_len, self._vhalf)
            elapsed = time.perf_counter() - call_start
            sim.t = t
            self.time_debt = debt
            self._hist_len += k
            steps += k
            self.substeps_now = max(self.substeps_now, int(nsub))
            # Keep each call around half a millisecond, so the budget check
            # below stays responsive.
            if elapsed < 0.0002 and k >= chunk:
                chunk = min(chunk * 2, HISTORY_CAPACITY)
            elif elapsed > 0.001 and chunk > 16:
                chunk //= 2
            if status == 2:                       # snapshot due
                self._record_snapshot()
            elif status == 1:                     # collision in the next piece
                self._flush_history()
                self._step_piece(h)               # numpy step: merges, bookkeeping
                self.time_debt -= abs(h)
                steps += 1
                sim = self.sim
            elif k < min(chunk, room):            # debt paid
                break
            if time.perf_counter() - start > budget:
                self.time_debt = 0.0
                self.budget_hit = True
                break
        self._chunk = chunk
        self._flush_history()
        if self.direction < 0:
            # Same rule as _step_piece: running backwards discards the
            # recording we pass.
            while self.tape_times and self.tape_times[-1] > sim.t:
                self.tape.pop()
                self.tape_times.pop()
        return steps

    def _ensure_history(self, n: int) -> None:
        """(Re)allocate the step-history buffer for n bodies."""
        hp = getattr(self, "_hist_pos", None)
        if hp is not None and hp.shape[1] == n:
            return
        if hp is not None and self._hist_len:
            self._flush_history()
        self._hist_t = np.empty(HISTORY_CAPACITY)
        self._hist_pos = np.empty((HISTORY_CAPACITY, n, 2))
        self._vhalf = np.empty((n, 2))
        self._hist_len = 0

    def _flush_history(self) -> None:
        """Turn the buffered step history into trail points (vectorised).

        Gives the same result as sampling after every step:
          * planets, the Sun and moons take a point every trail interval of
            simulated time: we compute those sample times and look them up
            in the history with a binary search (np.searchsorted);
          * launched objects take a point whenever they have moved a set
            fraction of their distance from the Sun (section 10): we add up
            each step's movement in units of that threshold and take a point
            each time the running total passes a whole number.
        """
        n_hist = getattr(self, "_hist_len", 0)
        if not n_hist:
            return
        T = self._hist_t[:n_hist]
        P = self._hist_pos[:n_hist]
        sign = 1.0 if T[-1] >= T[0] else -1.0
        tt = T * sign                                     # increasing
        for i in range(self.n):
            interval = self.trail_interval[i]
            if not math.isfinite(interval):
                continue
            last = self.trail_last_t[i] * sign
            count = int((tt[-1] - last) // interval)
            if count <= 0:
                continue
            maxlen = self.trails[i].maxlen or count
            first = max(1, count - maxlen + 1)            # older ones would drop anyway
            targets = last + interval * np.arange(first, count + 1)
            idx = np.unique(np.minimum(np.searchsorted(tt, targets), n_hist - 1))
            self.trails[i].extend(map(tuple, P[idx, i].tolist()))
            self.trail_last_t[i] = float(T[idx[-1]])
        for i in self.launched_idx:
            pts = P[:, i]
            prev = np.vstack([np.array(self.trails[i][-1])[None, :], pts[:-1]])
            moved = np.hypot(*(pts - prev).T)
            r_sun = np.hypot(*(pts - P[:, 0]).T)
            thr = np.maximum(LAUNCH_TRAIL_FRACTION * r_sun, LAUNCH_TRAIL_MIN_STEP)
            progress = np.cumsum(moved / thr)
            idx = np.flatnonzero(np.diff(np.floor(np.concatenate([[0.0], progress]))) > 0)
            if len(idx):
                self.trails[i].extend(map(tuple, pts[idx].tolist()))
        self._hist_len = 0
        self._refresh_trail_gate()

    def update(self, frame_dt: float) -> None:
        """Advance the simulation to match the requested time warp.

        The warp says how many simulated seconds should pass per real second.
        That amount is added to a "time debt", and fixed-size leapfrog steps
        are taken until the remaining debt is less than one step.  Keeping
        dt fixed (instead of stretching it to fit the frame) preserves the
        integrator's symplectic, energy-conserving behaviour.  If the steps
        don't fit in SIM_BUDGET_SECONDS of wall time, the remaining debt is
        forgiven so the frame rate stays smooth.

        The leftover debt (less than one step) is then used to extrapolate
        the DISPLAYED positions, which is what keeps slow motion smooth
        (section 9).
        """
        self._continuous_input(frame_dt)

        self._update_shuttle_input()
        if self.shuttle:
            # Hold time counts frame time (capped per frame), so a hitch
            # can't make the speed lurch upward.
            self.shuttle_held += frame_dt
        if self.shuttle == -1:
            # Rewinding plays the recording backwards; no physics at all.
            self._rewind_frame(frame_dt)
            self.steps_last_frame = 0
            self.budget_hit = False
            if self.camera.follow is not None and self.camera.follow < len(self.display_pos):
                self.camera.center = self.display_pos[self.camera.follow].copy()
            self.achieved_rate += 0.1 * (self._shuttle_rate() - self.achieved_rate)
            self._expire_effects()
            return
        if self.shuttle == 1:
            # Fast-forward: play on at the (growing) shuttle speed, even if
            # paused.  Physics gets the rest of each frame (see below).
            self.time_debt += self._shuttle_rate() * frame_dt
        elif not self.paused and not self.scrubbing:
            self.time_debt += WARP_LEVELS[self.warp_i] * frame_dt
        if self.shuttle == 1 or self._was_capped:
            # Give physics what's left of a frame at the target frame rate
            # after drawing (measured), so FPS stays high while racing ahead.
            fps = FAST_FORWARD_FPS if FAST.enabled else FAST_FORWARD_FPS_NUMPY
            budget = max(MIN_PHYSICS_BUDGET, 1.0 / fps - self.draw_time)
        else:
            budget = SIM_BUDGET_SECONDS

        t_before = self.display_t
        start = time.perf_counter()
        self.budget_hit = False
        self.substeps_now = 1
        if FAST.enabled:
            steps = self._advance_compiled(start, budget)
        else:
            steps = self._advance_numpy(start, budget)
        self.steps_last_frame = steps
        if self.shuttle == 0:
            self._was_capped = self.budget_hit and not self.paused

        # Smooth display between physics steps: second-order Taylor series.
        tau = self.direction * self.time_debt
        self.display_t = self.sim.t + tau
        self.display_pos = self.sim.pos + self.sim.vel * tau + 0.5 * self.sim.acc * tau * tau

        # Smoothed achieved warp (simulated seconds per real second).
        if frame_dt > 0:
            rate = abs(self.display_t - t_before) / frame_dt
            self.achieved_rate += 0.1 * (rate - self.achieved_rate)

        self.energy_drift = (self.sim.total_energy() - self.E0) / abs(self.E0)
        if self.launch_count and steps:     # only after something was launched
            self._check_escapes()

        if self.camera.follow is not None:
            self.camera.center = self.display_pos[self.camera.follow].copy()

        self._expire_effects()

    def _expire_effects(self) -> None:
        now = time.monotonic()
        self.toasts = [(t, exp) for t, exp in self.toasts if exp > now]
        self.flashes = [(p, t0) for p, t0 in self.flashes if now - t0 < 1.5]

    # ----------------------------------------------------------------- render

    def _body_radius_px(self, i: int) -> float:
        """On-screen radius of body i in the current size mode."""
        r = self.specs[i].radius
        if self.true_scale and not self.camera.log_mode:
            w, h = self.screen.get_size()
            # Clamp so pygame never tries to rasterise a million-pixel circle.
            return min(max(1.0, r * self.camera.scale), 4.0 * max(w, h))
        # Exaggerated (always used in the log view, where "true size" has no
        # meaning because the map has no single scale).
        exag = EXAG_BASE_PX + EXAG_PX_PER_DECADE * (math.log10(max(r, 1.0) / 1000) - 3)
        return max(2.0, exag) * self.ui

    def _ensure_starfield(self) -> None:
        """A static background of faint stars, rebuilt when the window resizes."""
        size = self.screen.get_size()
        if self.starfield is not None and self.starfield.get_size() == size:
            return
        surf = pygame.Surface(size)
        surf.fill(BACKGROUND)
        rng = random.Random(42)  # fixed seed: same sky every time
        for _ in range(size[0] * size[1] // 2500):
            b = rng.randint(50, 200)
            tint = rng.choice([(1, 1, 1), (1, 0.9, 0.8), (0.85, 0.9, 1)])
            color = tuple(int(b * c) for c in tint)
            surf.set_at((rng.randrange(size[0]), rng.randrange(size[1])), color)
        self.starfield = surf

    def _sun_glow(self, radius: int):
        """Cached translucent radial gradient drawn behind the Sun."""
        if radius not in self.glow_cache:
            size = radius * 6
            surf = pygame.Surface((size, size), pygame.SRCALPHA)
            layers = 14
            for k in range(layers, 0, -1):  # outer (faint) to inner (bright)
                rr = radius + 2 * radius * k / layers
                alpha = int(4 + 70 * (1 - k / layers) ** 1.5)
                pygame.draw.circle(surf, (255, 190, 70, alpha), (size // 2, size // 2), int(rr))
            self.glow_cache[radius] = surf
        return self.glow_cache[radius]

    def _label(self, text: str, color=(200, 205, 220), font=None):
        """Rendered text, cached (labels and readouts repeat constantly)."""
        font = font or self.font_small
        key = (text, color, id(font))
        if key not in self.label_cache:
            if len(self.label_cache) > 500:
                self.label_cache.clear()
            self.label_cache[key] = font.render(text, True, color)
        return self.label_cache[key]

    def _compute_layout(self, size: Tuple[int, int]) -> None:
        """Screen positions, radii and visibility for every body this frame.

        In exaggerated mode a moon is hidden when it would overlap its
        planet's disc - otherwise the Moon would sit on top of Earth whenever
        you're zoomed out.  Zoom in on Earth and it separates.
        """
        self.screen_pos = self.camera.world_to_screen(self.display_pos, size)
        self.screen_radius = np.array([self._body_radius_px(i) for i in range(self.n)])
        self.visible = np.ones(self.n, dtype=bool)
        if self.true_scale and not self.camera.log_mode:
            return
        for i, p in enumerate(self.parent_idx):
            if p is None or self.specs[p].parent is None or self.specs[i].launched:
                continue  # the Sun, a planet, or a launched object
            sep = math.hypot(*(self.screen_pos[i] - self.screen_pos[p]))
            if sep < self.screen_radius[i] + self.screen_radius[p] + 3:
                self.visible[i] = False

    def _draw_polyline(self, world_pts: np.ndarray, color, size: Tuple[int, int],
                       dashed: bool = False) -> None:
        """Draw a world-space polyline, safely clipped to a region near the window.

        Points far outside the window are dropped (pygame dislikes huge
        coordinates) and the line is split wherever that happens, so no
        false straight lines are drawn across the screen.
        """
        if len(world_pts) < 2:
            return
        w, h = size
        margin = 4 * max(w, h)
        scr = self.camera.world_to_screen(world_pts, size)
        inside = (np.abs(scr[:, 0] - w / 2) < margin) & (np.abs(scr[:, 1] - h / 2) < margin)
        if inside.all():
            runs = [scr]
        else:
            # Split at every out-of-range point; each run after the first
            # begins with that point, so drop it.
            breaks = np.flatnonzero(~inside)
            runs = [run if k == 0 else run[1:] for k, run in enumerate(np.split(scr, breaks))]
        for run in runs:
            if len(run) < 2:
                continue
            if dashed:
                # Draw every other segment for a dashed look.
                for a in range(0, len(run) - 1, 2):
                    pygame.draw.aaline(self.screen, color, run[a].tolist(), run[a + 1].tolist())
            else:
                pygame.draw.aalines(self.screen, color, False, run.tolist())

    def _draw_trails(self, size: Tuple[int, int]) -> None:
        """Each body's recent path, ending at its current (displayed) position."""
        for i, trail in enumerate(self.trails):
            if len(trail) < 1 or not self.visible[i]:
                continue
            world = np.vstack([np.array(trail), self.display_pos[i]])
            color = tuple(int(c * 0.45) for c in self.specs[i].color)
            self._draw_polyline(world, color, size)

    def _draw_log_rings(self, size: Tuple[int, int]) -> None:
        """Faint circles at round distances from the view centre (log view)."""
        w, h = size
        cx, cy = w / 2, h / 2
        A = self.camera.log_px_per_decade(size)
        max_r = math.hypot(w, h) / 2
        last = -1e9
        for d in LOG_RING_DISTANCES:
            rs = A * math.log10(1 + d / self.camera.log_r0)
            if rs < 14 * self.ui or rs > max_r or rs - last < 22 * self.ui:
                continue
            last = rs
            pygame.draw.circle(self.screen, (38, 44, 70), (int(cx), int(cy)), int(rs), 1)
            label = self._label(format_distance(d), (90, 100, 135))
            self.screen.blit(label, (cx + rs * 0.7071 + self.px(3),
                                     cy - rs * 0.7071 - label.get_height()))

    def _draw_bodies(self) -> None:
        w, h = self.screen.get_size()
        for i, s in enumerate(self.specs):
            if not self.visible[i]:
                continue
            x, y = self.screen_pos[i]
            r = self.screen_radius[i]
            # Cull bodies whose disc (plus glow/ring, ~3 radii) is entirely
            # off-screen.  Besides saving work, this matters for correctness:
            # when zoomed in on the Moon, Neptune sits billions of pixels
            # away, beyond the integer range pygame accepts for coordinates.
            reach = 3 * r + 6
            if abs(x - w / 2) > w / 2 + reach or abs(y - h / 2) > h / 2 + reach:
                continue
            ix, iy, ir = int(round(x)), int(round(y)), max(1, int(round(r)))
            if s.parent is None and ir < 300:   # glow around the star
                glow = self._sun_glow(ir)
                self.screen.blit(glow, (ix - glow.get_width() // 2, iy - glow.get_height() // 2))
            if s.name == "Saturn" and not (self.true_scale and not self.camera.log_mode):
                pygame.draw.circle(self.screen, (190, 175, 135), (ix, iy),
                                   int(ir * 1.9), max(1, int(ir * 0.35)))
            if s.launched:   # a little halo so launched objects stand out
                pygame.draw.circle(self.screen, tuple(c // 3 for c in s.color), (ix, iy), ir + self.px(3), 1)
            pygame.draw.circle(self.screen, s.color, (ix, iy), ir)
            if i == self.camera.follow:
                pygame.draw.circle(self.screen, (240, 240, 255), (ix, iy), ir + self.px(5), self.px(1))

    def _draw_flashes(self, size: Tuple[int, int]) -> None:
        """Expanding rings where collisions happened."""
        now = time.monotonic()
        w, h = size
        for world, t0 in self.flashes:
            age = now - t0
            x, y = self.camera.world_to_screen(world, size)
            if abs(x - w / 2) > w or abs(y - h / 2) > h:
                continue
            radius = self.px(6 + 60 * age)
            fade = max(0.0, 1.0 - age / 1.5)
            color = (int(255 * fade), int(200 * fade), int(90 * fade))
            pygame.draw.circle(self.screen, color, (int(x), int(y)), radius, 2)

    def _draw_labels(self) -> None:
        w, h = self.screen.get_size()
        for i, s in enumerate(self.specs):
            if not self.visible[i]:
                continue
            x, y = self.screen_pos[i]
            if not (-50 < x < w + 50 and -50 < y < h + 50):
                continue
            r = self.screen_radius[i]
            label = self._label(s.name)
            self.screen.blit(label, (x + r + self.px(4), y - r - label.get_height() * 0.8))

    def _draw_panel(self, lines, pos, anchor: str = "topleft", font=None,
                    cache_key: Optional[str] = None, max_age: float = 0.0):
        """Draw lines of text on a translucent rounded box.

        `lines` items are either strings or (text, color) tuples.  `anchor`
        names the pygame.Rect attribute that `pos` refers to.  Returns the
        panel's Rect (the launcher uses it for mouse hit-testing).

        Rendering text is one of the most expensive things pygame does, and
        at 200 fps re-rendering every panel every frame costs several
        milliseconds - time the physics could use.  With a cache_key, the
        finished panel (background + text) is kept as one image and simply
        re-blitted until it is max_age seconds old.  A ~15 Hz refresh is
        indistinguishable for readouts like the date.
        """
        now = time.monotonic()
        cache = self.__dict__.setdefault("_panel_cache", {})
        if cache_key is not None:
            hit = cache.get(cache_key)
            if hit is not None and now - hit[0] < max_age and hit[1] == (tuple(pos), anchor):
                self.screen.blit(hit[2], hit[3])
                return hit[3].copy()
        font = font or self.font
        items = [(l, HUD_TEXT) if isinstance(l, str) else l for l in lines]
        surfs = [font.render(text, True, color) for text, color in items]
        pad, lh = self.pad, font.get_linesize()
        width = max(s.get_width() for s in surfs) + 2 * pad
        height = lh * len(surfs) + 2 * pad
        rect = pygame.Rect(0, 0, width, height)
        setattr(rect, anchor, pos)
        panel = pygame.Surface(rect.size, pygame.SRCALPHA)
        pygame.draw.rect(panel, (12, 14, 30, 190), panel.get_rect(), border_radius=8)
        pygame.draw.rect(panel, (70, 80, 120, 200), panel.get_rect(), 1, border_radius=8)
        for k, surf in enumerate(surfs):
            panel.blit(surf, (pad, pad + k * lh))
        self.screen.blit(panel, rect)
        if cache_key is not None:
            cache[cache_key] = (now, (tuple(pos), anchor), panel, rect.copy())
        return rect

    def _draw_hud(self) -> None:
        """Top-left status: date, time warp, step size, energy conservation."""
        size = self.screen.get_size()
        want = WARP_LEVELS[self.warp_i]
        status = "PAUSED" if self.paused else ("REVERSED" if self.direction < 0 else "running")
        status_color = HUD_WARN if (self.paused or self.direction < 0) else HUD_DIM
        if self.shuttle == 1:
            status, status_color = "FAST-FORWARD", HUD_ACCENT
        elif self.shuttle == -1:
            status, status_color = "REWIND (recording)", HUD_ACCENT
        elif self.tape_times and self.sim.t < self.tape_times[-1] - 1.0:
            status += "  (replaying recording)"
            status_color = HUD_ACCENT
        warp_line = f"Warp:  {format_rate(want)}"
        if not self.paused and self.achieved_rate < 0.9 * want:
            warp_line += f"  (actual {format_rate(max(self.achieved_rate, 1e-9))})"
        drift = self.energy_drift
        drift_color = HUD_TEXT if abs(drift) < 1e-6 else HUD_WARN
        follow = (self.specs[self.camera.follow].name
                  if self.camera.follow is not None else "free camera")
        if self.camera.log_mode:
            view = (f"View:  {follow}, LOG  r0 = {format_distance(self.camera.log_r0)}, "
                    f"edge = {format_distance(self.camera.log_edge)}")
        else:
            view = f"View:  {follow}, 1 px = {format_distance(1 / self.camera.scale)}"
        lines = [
            (f"Date:  {format_sim_date(self.display_t)}", HUD_TEXT),
            (warp_line, HUD_TEXT),
            (f"Time:  {status}", status_color),
            (f"Step:  dt = {format_duration(DT_LEVELS[self.dt_i])}, "
             f"{self.steps_last_frame} steps/frame", HUD_TEXT),
        ]
        if self.substeps_now > 1:
            lines.append((f"       close encounter: dt / {self.substeps_now} "
                          f"= {format_duration(DT_LEVELS[self.dt_i] / self.substeps_now)}",
                          HUD_ACCENT))
        if self.budget_hit:
            lines.append(("       CPU-limited: warp capped", HUD_WARN))
        lines += [
            (f"Energy drift dE/E0: {drift:+.2e}", drift_color),
            (view, HUD_TEXT),
            (f"Physics: {FAST.reason}", HUD_DIM if FAST.enabled else HUD_WARN),
            (f"Bodies: {self.n} ({len(self.launched_idx)} launched)   "
             f"Sizes: {'true' if self.true_scale and not self.camera.log_mode else 'exaggerated'}"
             f"   FPS {self.clock.get_fps():.0f}", HUD_DIM),
        ]
        self._draw_panel(lines, (self.px(10), self.px(10)), cache_key="hud", max_age=PANEL_REFRESH)

        w, h = size
        if not self.launcher_open:
            hint = self._label("H: help   N: launch   G: log view   "
                               "hold Shift+. fast-forward / Shift+, rewind", HUD_DIM)
            self.screen.blit(hint, (self.px(12), self.transport_rect.y - hint.get_height() - self.px(6)))

    def _draw_info_panel(self) -> None:
        """Top-right: physical & orbital data for the followed body."""
        i = self.camera.follow
        if i is None:
            return
        s = self.specs[i]
        mass = float(self.sim.m[i])
        lines = [(s.name + ("  (launched)" if s.launched else ""), s.color),
                 f"Mass:     {format_mass(mass)}",
                 f"Radius:   {s.radius / 1000:,.0f} km"]
        p = self.parent_idx[i]
        if p is None:
            # The Sun: show its wobble about the barycentre.
            off = float(np.hypot(*self.sim.pos[i]))
            spd = float(np.hypot(*self.sim.vel[i]))
            lines += [f"From barycentre: {off / 1000:,.0f} km",
                      f"                 ({off / s.radius:.2f} solar radii)",
                      f"Speed:    {spd:.2f} m/s"]
        else:
            parent = self.specs[p]
            r = self.sim.pos[i] - self.sim.pos[p]
            v = self.sim.vel[i] - self.sim.vel[p]
            mu = G * (float(self.sim.m[p]) + mass)
            a, e, period = osculating_elements(r, v, mu)
            r_mag, v_mag = float(np.hypot(*r)), float(np.hypot(*v))
            lines += [f"Distance to {parent.name}: {format_distance(r_mag)}",
                      f"Speed rel. {parent.name}:  {v_mag / 1000:.3f} km/s",
                      ("Osculating orbit:", HUD_DIM)]
            if period:
                lines += [f"  a = {format_distance(a)}",
                          f"  e = {e:.5f}",
                          f"  P = {format_duration(period)}"]
            else:
                # Hyperbolic: speed at "infinity" from v^2 = v_inf^2 + 2 mu / r
                v_inf = math.sqrt(max(v_mag ** 2 - 2 * mu / r_mag, 0.0))
                lines += [(f"  UNBOUND (hyperbolic), e = {e:.4f}", HUD_WARN),
                          f"  v_inf = {v_inf / 1000:.3f} km/s"]
        w, _ = self.screen.get_size()
        self._draw_panel(lines, (w - self.px(10), self.px(10)), anchor="topright",
                         cache_key="info", max_age=PANEL_REFRESH)

    def _draw_scale_bar(self) -> None:
        """A bar of a 'round' length (1, 2 or 5 x 10^n) about 150 px long."""
        w, h = self.screen.get_size()
        target_m = self.px(150) / self.camera.scale
        unit, unit_m = ("AU", AU) if target_m >= 0.05 * AU else ("km", 1000.0)
        value = target_m / unit_m
        base = 10 ** math.floor(math.log10(value))
        nice = next(m * base for m in (5, 2, 1) if m * base <= value)
        px = nice * unit_m * self.camera.scale
        x2, y = w - self.px(20), self.transport_rect.y - self.px(14)
        x1 = x2 - px
        pygame.draw.line(self.screen, HUD_TEXT, (x1, y), (x2, y), 2)
        pygame.draw.line(self.screen, HUD_TEXT, (x1, y - 5), (x1, y + 5), 2)
        pygame.draw.line(self.screen, HUD_TEXT, (x2, y - 5), (x2, y + 5), 2)
        txt = self._label(f"{nice:g} {unit}", HUD_TEXT)
        self.screen.blit(txt, (x1 + (px - txt.get_width()) / 2, y - txt.get_height() - self.px(6)))

    def _draw_launcher(self, size: Tuple[int, int]) -> None:
        """Launcher panel, aim arrow, speed rings, preview and readouts."""
        w, h = size
        blink = "_" if int(time.monotonic() * 2) % 2 == 0 else " "
        lines = [("LAUNCHER", HUD_ACCENT)]
        for name, label in (("mass", "Mass "), ("speed", "Speed")):
            focused = self.launch_focus == name
            text = self.launch_fields[name] + (blink if focused else "")
            try:
                if name == "mass":
                    note = f"  = {format_mass(parse_mass(self.launch_fields[name]))}"
                else:
                    sp = parse_speed(self.launch_fields[name])
                    note = ("  = set by drag length" if sp is None
                            else f"  = {sp / 1000:,.4g} km/s, drag sets direction only")
                ok = True
            except ValueError:
                note, ok = "  (invalid)", False
            color = (HUD_TEXT if focused else HUD_DIM) if ok else HUD_WARN
            lines.append((f"{'>' if focused else ' '} {label}: {text}{note}", color))
        lines += [("Click to place, drag to aim, release to fire.", HUD_DIM),
                  ("Longer drag = faster (log scale, up to 10% of c).", HUD_DIM),
                  ("Mouse wheel while aiming = mass (x3 per notch).", HUD_DIM),
                  ("Click without dragging = drop it at rest.", HUD_DIM),
                  ("Type a speed number to fix the speed instead.", HUD_DIM),
                  ("Tab: switch field   Right-click: cancel   Esc: close", HUD_DIM)]
        if self.launch_error:
            lines.append((self.launch_error, HUD_WARN))
        rect = self._draw_panel(lines, (self.px(10), h - self.px(10)), anchor="bottomleft",
                                cache_key="launcher", max_age=PANEL_REFRESH)
        pad, lh = self.pad, self.font.get_linesize()
        self.launch_panel_rect = rect
        self.launch_field_rects = {
            "mass": pygame.Rect(rect.x, rect.y + pad + 1 * lh, rect.w, lh),
            "speed": pygame.Rect(rect.x, rect.y + pad + 2 * lh, rect.w, lh)}

        sun = self.sim.pos[0]
        if self.aim_start_world is None:
            # Not aiming yet: show how far the cursor is from the Sun, to
            # help place objects "outside the solar system".
            mx, my = self.mouse_px
            if not rect.collidepoint((mx, my)):
                world = self.camera.screen_to_world(mx, my, size)
                txt = self._label(f"{format_distance(math.hypot(*(world - sun)))} from Sun",
                                  HUD_ACCENT)
                self.screen.blit(txt, (mx + self.px(14), my + self.px(10)))
            return

        # ---- Aiming ------------------------------------------------------
        s_px = self.camera.world_to_screen(self.aim_start_world, size)
        sx, sy = int(s_px[0]), int(s_px[1])
        try:
            mass, speed, _, dragging = self._aim_solution()
            drag_mode = parse_speed(self.launch_fields["speed"]) is None
        except ValueError:
            mass, speed, dragging, drag_mode = None, 0.0, False, False

        # Speed guide rings: how far to drag for each speed (drag mode only).
        if drag_mode:
            for decade in range(1, 6):
                radius = decade * DRAG_PX_PER_DECADE * self.ui
                kms = drag_speed(decade * DRAG_PX_PER_DECADE) / 1000
                pygame.draw.circle(self.screen, (60, 64, 40), (sx, sy), int(radius), 1)
                label = self._label(f"{kms:,.0f} km/s", (130, 130, 90))
                self.screen.blit(label, (sx + radius * 0.7071 + self.px(2),
                                         sy + radius * 0.7071 - label.get_height() / 2))

        self._draw_preview(size)
        m_px = self.aim_mouse_px or (sx, sy)
        pygame.draw.circle(self.screen, HUD_ACCENT, (sx, sy), self.px(5), self.px(1))
        if dragging:
            pygame.draw.line(self.screen, HUD_ACCENT, (sx, sy), m_px, self.px(2))
            ang = math.atan2(m_px[1] - sy, m_px[0] - sx)
            for da in (2.6, -2.6):  # arrowhead
                tip = (m_px[0] + self.px(10) * math.cos(ang + da),
                       m_px[1] + self.px(10) * math.sin(ang + da))
                pygame.draw.line(self.screen, HUD_ACCENT, m_px, tip, self.px(2))
        if mass is None:
            readout = ["fix the launcher fields"]
        else:
            what = (f"{speed / 1000:,.4g} km/s" if (dragging or not drag_mode)
                    else "dropped at rest")
            if not dragging and not drag_mode:
                what += " at the Sun"
            readout = [f"{short_mass(mass)}, {what}",
                       f"start {format_distance(math.hypot(*(self.aim_start_world - sun)))} "
                       f"from Sun   (wheel: mass)"]
        y = m_px[1] + self.px(10)
        for text in readout:
            label = self._label(text, HUD_ACCENT)
            self.screen.blit(label, (m_px[0] + self.px(14), y))
            y += label.get_height()

    def _draw_preview(self, size: Tuple[int, int]) -> None:
        """Dashed Sun-only trajectory preview for the current aim (cached)."""
        try:
            mass, speed, direction, _ = self._aim_solution()
        except ValueError:
            return
        sun_pos = self.sim.pos[0]
        key = (tuple(np.round(self.aim_start_world, -3)), tuple(np.round(direction, 6)),
               round(speed, 3), mass)
        if key != self._preview_key:
            r0 = self.aim_start_world - sun_pos
            v0 = speed * direction          # already relative to the Sun
            mu = G * (float(self.sim.m[0]) + mass)
            start_r = math.hypot(*r0)
            pts, hit = predict_path(r0, v0, mu, float(self.sim.R[0]),
                                    max_r=max(1.5 * start_r, 150 * AU))
            self._preview = (np.array(pts), hit)
            self._preview_key = key
        rel_pts, hit = self._preview
        world = rel_pts + sun_pos          # drawn relative to where the Sun is now
        self._draw_polyline(world, (200, 200, 140), size, dashed=True)
        if hit:
            x, y = self.camera.world_to_screen(world[-1], size)
            w, h = size
            if abs(x - w / 2) < w and abs(y - h / 2) < h:
                self.screen.blit(self._label("hits the Sun!", HUD_WARN),
                                 (x + self.px(6), y - self.px(16)))

    # -------------------------------------------------------- the video bar

    def _layout_transport(self, size: Tuple[int, int]) -> None:
        """Place the video bar along the bottom (right of the launcher if open).

        Left to right:  rewind (hold) | slower | play/pause | faster |
                        fast-forward (hold) | timeline (recording) | speed
        """
        w, h = size
        margin, bh, bw, gap = self.px(10), self.px(32), self.px(36), self.px(4)
        x0, x1 = margin, w - margin
        if self.launcher_open and self.launch_panel_rect is not None:
            x0 = self.launch_panel_rect.right + margin
        width = x1 - x0
        if not (self.launcher_open and self.launch_panel_rect is not None):
            width = min(width, self.px(900))
            x0 = (w - width) // 2
        y = h - margin - bh
        self.transport = {}
        x = x0 + gap
        for name in ("back", "slower", "play", "faster", "fwd"):
            self.transport[name] = pygame.Rect(x, y + gap, bw, bh - 2 * gap)
            x += bw + gap
        x += gap
        speed_w = self.px(118)
        tl_w = x0 + width - speed_w - gap * 2 - x
        if tl_w >= self.px(60):
            self.transport["timeline"] = pygame.Rect(x, y + bh // 2 - self.px(6), tl_w, self.px(12))
            x += tl_w + gap * 2
        self.transport["speed"] = pygame.Rect(x, y + gap, max(speed_w, 1), bh - 2 * gap)
        self.transport_rect = pygame.Rect(x0, y, width, bh)

    def _timeline_x_to_time(self, x: float) -> float:
        r = self.transport["timeline"]
        t0, t1 = self._timeline_range
        frac = min(1.0, max(0.0, (x - r.x) / max(r.w, 1)))
        return t0 + frac * (t1 - t0)

    def _transport_click(self, pos) -> None:
        """Handle a left click on the video bar."""
        for name, rect in self.transport.items():
            if not rect.collidepoint(pos):
                continue
            if name in ("back", "fwd"):
                self.mouse_hold = name               # active while the button is held
            elif name == "slower":
                self.warp_i = max(0, self.warp_i - 1)
            elif name == "play":
                self.paused = not self.paused
            elif name == "faster":
                self.warp_i = min(len(WARP_LEVELS) - 1, self.warp_i + 1)
            elif name == "timeline":
                self.scrubbing = True
                self._scrub_to(pos[0])
            return

    def _scrub_to(self, x: float) -> None:
        """Seek to the recorded moment under timeline position x."""
        if "timeline" not in self.transport or not self.tape_times:
            return
        target = min(self._timeline_x_to_time(x), self.tape_times[-1])
        k = max(0, bisect.bisect_right(self.tape_times, target) - 1)
        if abs(self.tape_times[k] - self.sim.t) > 1e-6 or self.time_debt:
            self._restore(k)

    def _draw_icon(self, kind: str, rect, color) -> None:
        """Video-style button icons drawn from triangles and bars."""
        cx, cy = rect.centerx, rect.centery
        s = self.px(6)

        def tri(x, direction):            # triangle pointing left (-1) or right (+1)
            pts = [(x - direction * s * 0.7, cy - s), (x - direction * s * 0.7, cy + s),
                   (x + direction * s * 0.9, cy)]
            pygame.draw.polygon(self.screen, color, pts)

        def bar(x):
            pygame.draw.rect(self.screen, color, pygame.Rect(int(x - s * 0.25), cy - s,
                                                             max(2, int(s * 0.5)), 2 * s))
        if kind == "play":
            if self.paused:
                tri(cx, +1)
            else:
                bar(cx - s * 0.55)
                bar(cx + s * 0.55)
        elif kind == "slower":
            tri(cx - s * 0.4, -1)
            tri(cx + s * 1.0, -1)
        elif kind == "faster":
            tri(cx - s * 1.0, +1)
            tri(cx + s * 0.4, +1)
        elif kind == "back":
            bar(cx - s * 1.5)
            tri(cx - s * 0.2, -1)
            tri(cx + s * 1.2, -1)
        elif kind == "fwd":
            tri(cx - s * 1.2, +1)
            tri(cx + s * 0.2, +1)
            bar(cx + s * 1.5)

    def _draw_transport(self, size: Tuple[int, int]) -> None:
        """Draw the video bar, the timeline and the hover tooltip."""
        bar_rect = self.transport_rect
        bg = self.__dict__.get("_bar_bg")
        if bg is None or bg.get_size() != bar_rect.size:      # rebuilt only on resize
            bg = pygame.Surface(bar_rect.size, pygame.SRCALPHA)
            pygame.draw.rect(bg, (12, 14, 30, 210), bg.get_rect(), border_radius=self.px(8))
            pygame.draw.rect(bg, (70, 80, 120, 220), bg.get_rect(), 1, border_radius=self.px(8))
            self._bar_bg = bg
        self.screen.blit(bg, bar_rect)
        mouse = self.mouse_px
        tips = {"back": "Hold to rewind (Shift+,)",
                "slower": "Slower (,)",
                "play": "Play (Space)" if self.paused else "Pause (Space)",
                "faster": "Faster (.)",
                "fwd": "Hold to fast-forward (Shift+.)",
                "timeline": "Recording: drag to scrub back and forth",
                "speed": "Simulated time per real second"}
        hovered = None
        for name, rect in self.transport.items():
            if rect.collidepoint(mouse):
                hovered = name
            if name in ("back", "slower", "play", "faster", "fwd"):
                fill = (52, 60, 96) if rect.collidepoint(mouse) else (28, 32, 56)
                if (name == "fwd" and self.shuttle == 1) or (name == "back" and self.shuttle == -1):
                    fill = (120, 96, 30)
                pygame.draw.rect(self.screen, fill, rect, border_radius=self.px(5))
                self._draw_icon(name, rect, HUD_TEXT)
            elif name == "speed":
                if self.shuttle:
                    arrows = ">>" if self.shuttle == 1 else "<<"
                    text = f"{arrows} {format_rate(max(self.achieved_rate, 1.0))}"
                    color = HUD_ACCENT
                elif self.paused:
                    text, color = "paused", HUD_WARN
                else:
                    text = format_rate(WARP_LEVELS[self.warp_i])
                    text = ("-" if self.direction < 0 else "") + text
                    color = HUD_TEXT
                label = self._label(text, color)
                self.screen.blit(label, label.get_rect(midleft=(rect.x + self.px(4), rect.centery)))
            elif name == "timeline":
                self._draw_timeline(rect)
        if hovered:
            tip = tips[hovered]
            if hovered == "timeline" and self.tape_times:
                tip = f"{format_sim_date(self._timeline_x_to_time(mouse[0]))[:10]}  -  {tip}"
            label = self._label(tip, HUD_TEXT)
            r = label.get_rect(midbottom=(mouse[0], bar_rect.y - self.px(6)))
            r.clamp_ip(pygame.Rect(0, 0, *size))
            pygame.draw.rect(self.screen, (12, 14, 30), r.inflate(self.px(10), self.px(6)),
                             border_radius=self.px(4))
            self.screen.blit(label, r)

    def _draw_timeline(self, rect) -> None:
        """Timeline: the recorded span and the playhead.

        The track spans from the first recorded moment to the later of the
        end of the recording and the current time.
        """
        pygame.draw.rect(self.screen, (34, 38, 60), rect, border_radius=self.px(6))
        if not self.tape_times:
            return
        t0 = self.tape_times[0]
        t1 = max(self.tape_times[-1], self.display_t)
        if t1 - t0 < DAY:
            t1 = t0 + DAY
        self._timeline_range = (t0, t1)

        def x_of(t):
            return rect.x + (t - t0) / (t1 - t0) * rect.w
        # Recorded part.
        rec = pygame.Rect(rect.x, rect.y, max(1, int(x_of(self.tape_times[-1]) - rect.x)), rect.h)
        pygame.draw.rect(self.screen, (70, 96, 150), rec, border_radius=self.px(6))
        # Launch / deletion markers (branch points), cached between changes.
        key = (len(self.tape), self.tape_times[-1])
        if getattr(self, "_marks_key", None) != key:
            self._marks = [snap.t for snap in self.tape if snap.keep]
            self._marks_key = key
        for t_mark in self._marks:
            if t_mark > t0:
                xm = int(x_of(t_mark))
                pygame.draw.line(self.screen, (255, 120, 200), (xm, rect.y), (xm, rect.bottom), 1)
        # Playhead.
        xp = int(x_of(self.display_t))
        pygame.draw.circle(self.screen, (240, 240, 255), (xp, rect.centery), self.px(7))
        # Year labels at both ends.
        for t, side in ((t0, "left"), (t1, "right")):
            label = self._label(format_sim_date(t)[:4], HUD_DIM)
            if side == "left":
                pos = label.get_rect(bottomleft=(rect.x, rect.y - self.px(1)))
            else:
                pos = label.get_rect(bottomright=(rect.right, rect.y - self.px(1)))
            self.screen.blit(label, pos)

    def _draw_toasts(self, size: Tuple[int, int]) -> None:
        w, h = size
        y = self.transport_rect.y - self.px(14)
        if self.launcher_open and self.launch_panel_rect is not None:
            y = min(y, self.launch_panel_rect.y - self.px(10))
        for text, _ in reversed(self.toasts):
            surf = self._label(text, HUD_ACCENT, self.font)
            self.screen.blit(surf, ((w - surf.get_width()) // 2, y - surf.get_height()))
            y -= surf.get_height() + self.px(4)

    def _draw_help(self) -> None:
        w, h = self.screen.get_size()
        lines = [(HELP_LINES[0], HUD_ACCENT)] + HELP_LINES[1:]
        self._draw_panel(lines, (w // 2, h // 2), anchor="center", cache_key="help", max_age=1.0)

    def draw(self) -> None:
        size = self.screen.get_size()
        self._ensure_starfield()
        self.screen.blit(self.starfield, (0, 0))
        if self.camera.log_mode:
            self._draw_log_rings(size)
        self._compute_layout(size)
        self._layout_transport(size)
        if self.show_trails:
            self._draw_trails(size)
        self._draw_bodies()
        self._draw_flashes(size)
        if self.show_labels:
            self._draw_labels()
        self._draw_hud()
        self._draw_info_panel()
        if not self.camera.log_mode:
            self._draw_scale_bar()
        if self.launcher_open:
            self._draw_launcher(size)
            self._layout_transport(size)       # make room for the launcher panel
        self._draw_transport(size)
        self._draw_toasts(size)
        if self.show_help:
            self._draw_help()
        pygame.display.flip()

    # ------------------------------------------------------------- main loop

    def run(self, max_frames: int = 0, screenshot: Optional[str] = None) -> None:
        """The game loop.

        Args:
            max_frames: quit after this many frames (0 = run until closed).
                        Handy for automated tests.
            screenshot: if given, save the final frame to this image file.
        """
        frames = 0
        running = True
        while running:
            # tick() caps the frame rate and returns ms since the last frame.
            # Cap the step at 0.1 s so a stall (e.g. window dragging) doesn't
            # trigger a huge burst of catch-up physics.
            frame_dt = min(self.clock.tick(TARGET_FPS) / 1000.0, 0.1)
            running = self.handle_events()
            self.update(frame_dt)
            t_draw = time.perf_counter()
            self.draw()
            # Measured drawing time decides how much of a fast-forward frame
            # the physics may use (see update).
            self.draw_time += 0.1 * ((time.perf_counter() - t_draw) - self.draw_time)
            frames += 1
            if max_frames and frames >= max_frames:
                running = False
        if screenshot:
            pygame.image.save(self.screen, screenshot)
        pygame.quit()


# =============================================================================
# Headless self-test
# =============================================================================

def run_selftest(years: float = 10.0, dt: float = 3600.0, jit: bool = True) -> int:
    """Integrate without graphics and check the results against known values.

    Checks:
      * total energy is conserved (leapfrog should keep |dE/E0| tiny);
      * total momentum stays ~0 (it is conserved exactly up to round-off);
      * Earth's and Jupiter's osculating periods match reality;
      * the Moon stays between ~356,000 and ~407,000 km from Earth;
      * the log view's screen mapping inverts exactly;
      * a launched object fired at the Sun is caught by the swept collision
        test and merged with mass and momentum conserved;
      * the trajectory preview agrees with the real N-body flight.

    Returns a process exit code: 0 if every check passes, 1 otherwise.
    """
    init_fast_physics(jit)
    print("Physics engine:", FAST.reason)
    specs = SOLAR_SYSTEM
    idx = {s.name: i for i, s in enumerate(specs)}
    masses, pos, vel = build_initial_state(specs)
    radii = [s.radius for s in specs]
    sim = NBodySystem(masses, pos, vel, radii=radii)
    E0 = sim.total_energy()
    p_scale = float(np.sum(masses * np.hypot(vel[:, 0], vel[:, 1])))

    def period_of(name: str) -> float:
        i, p = idx[name], idx[specs[idx[name]].parent]
        mu = G * (masses[i] + masses[p])
        return osculating_elements(sim.pos[i] - sim.pos[p], sim.vel[i] - sim.vel[p], mu)[2]

    n_steps = int(years * YEAR / dt)
    e_i, m_i = idx["Earth"], idx["Moon"]
    moon_min, moon_max = math.inf, 0.0
    print(f"Integrating {len(specs)} bodies for {years:g} years "
          f"({n_steps:,} leapfrog steps of {format_duration(dt)})...")
    t0 = time.perf_counter()
    for _ in range(n_steps):
        sim.step(dt)
        d = math.hypot(*(sim.pos[m_i] - sim.pos[e_i]))
        moon_min, moon_max = min(moon_min, d), max(moon_max, d)
    elapsed = time.perf_counter() - t0

    drift = (sim.total_energy() - E0) / abs(E0)
    p_drift = float(np.hypot(*sim.total_momentum())) / p_scale
    earth_p = period_of("Earth") / DAY
    jup_p = period_of("Jupiter") / DAY

    checks = [
        ("Energy drift |dE/E0| < 1e-6", abs(drift) < 1e-6, f"{drift:+.3e}"),
        ("Momentum stays ~0", p_drift < 1e-12, f"{p_drift:.2e} (relative)"),
        ("Earth period ~365.26 d", abs(earth_p - 365.256) / 365.256 < 0.005, f"{earth_p:.2f} d"),
        ("Jupiter period ~4332.6 d", abs(jup_p - 4332.59) / 4332.59 < 0.01, f"{jup_p:.1f} d"),
        ("Moon distance 350k-410k km", moon_min > 350e6 and moon_max < 410e6,
         f"{moon_min / 1e3:,.0f} - {moon_max / 1e3:,.0f} km"),
    ]

    # --- Log view: world -> screen -> world must round-trip ----------------
    cam = Camera(1e-9)
    cam.log_mode = True
    size = (1280, 800)
    pts = np.array([[3.8e8, 1.0e7], [AU, -2 * AU], [-30 * AU, 5 * AU], [800 * AU, 900 * AU]])
    scr = cam.world_to_screen(pts, size)
    back = np.array([cam.screen_to_world(x, y, size) for x, y in scr])
    rt_err = float(np.max(np.hypot(*(back - pts).T) / np.hypot(*pts.T)))
    checks.append(("Log view round-trip exact", rt_err < 1e-9, f"{rt_err:.1e} relative"))

    # --- Launch an Earth-mass object straight at the Sun ------------------
    masses, pos, vel = build_initial_state(specs)
    sim = NBodySystem(masses, pos, vel, radii=radii)
    sun = idx["Sun"]
    start = sim.pos[sun] + np.array([0.3 * AU, 0.2 * AU])
    aim = (sim.pos[sun] - start) / np.hypot(*(sim.pos[sun] - start))
    obj = sim.add_body(M_EARTH, start, sim.vel[sun] + 60e3 * aim, estimate_radius(M_EARTH))
    mass_before = float(sim.m.sum())
    mom_before = sim.total_momentum()
    mom_scale = float(np.sum(sim.m * np.hypot(sim.vel[:, 0], sim.vel[:, 1])))
    event, steps = None, 0
    while event is None and steps < 24 * 200:
        event = sim.step(3600.0)
        steps += 1
    merged_ok = event is not None and event[0] == sun and event[1] == obj
    mom_err = float(np.hypot(*(sim.total_momentum() - mom_before))) / mom_scale
    checks += [
        ("Object fired at Sun collides", merged_ok,
         f"after {steps * 3600 / DAY:.1f} d" if event else "no collision"),
        ("Merge conserves mass", abs(float(sim.m.sum()) - mass_before) / mass_before < 1e-15,
         f"{len(sim.m)} bodies left"),
        ("Merge conserves momentum", mom_err < 1e-12, f"{mom_err:.1e} (relative)"),
    ]

    # --- A solar-mass impactor destroys Earth (heavier body survives) -----
    masses, pos, vel = build_initial_state(specs)
    sim = NBodySystem(masses, pos, vel, radii=radii)
    earth = idx["Earth"]
    start = sim.pos[earth] + np.array([-3.0e9, 0.0])
    obj = sim.add_body(M_SUN, start, sim.vel[earth] + np.array([500e3, 0.0]),
                       estimate_radius(M_SUN))
    for _ in range(48):
        sim.advance(3600.0)
    # The impactor is ~1.4 million km across, so it swallows the Moon too.
    survivors = np.flatnonzero(sim.launched)
    expected = M_SUN + M_EARTH + M_MOON
    destroyed = (len(survivors) == 1 and sim.n == len(specs) - 1
                 and abs(sim.m[survivors[0]] - expected) / expected < 1e-12)
    checks.append(("Massive impactor destroys Earth", destroyed,
                   "Earth+Moon absorbed, impactor survives" if destroyed
                   else f"{sim.n} bodies, launched={list(survivors)}"))

    # --- Fast close flyby: adaptive sub-steps vs. a fine reference -----------
    # A solar mass at 3000 km/s passes 300,000 km from Earth.  With plain
    # hourly steps the kick on Earth comes out ~18x too big (section 11).
    def flyby(step_fn, dt):
        masses, pos, vel = build_initial_state(specs)
        s2 = NBodySystem(masses, pos, vel)
        v_fly, half = 3000e3, 3 * 3600.0
        s2.add_body(M_SUN, s2.pos[earth] + np.array([-v_fly * half, 3e8]),
                    s2.vel[earth] + np.array([v_fly, 0.0]), 1.0)
        for _ in range(int(2 * half / dt)):
            step_fn(s2, dt)
        return float(np.hypot(*(s2.vel[earth] - s2.vel[0])))
    def plain(s2, dt):
        s2.launched[:] = False           # disable sub-stepping and collisions
        s2.step(dt)
    ref = flyby(plain, 2.0)
    adaptive = flyby(lambda s2, dt: s2.advance(dt), 3600.0)
    checks.append(("Fast flyby kick accurate", abs(adaptive - ref) / ref < 0.01,
                   f"{adaptive / 1e3:.1f} vs reference {ref / 1e3:.1f} km/s"))

    # --- Replay determinism (section 12) ----------------------------------
    # Restoring a snapshot and playing on must reproduce the recorded future
    # exactly - including sub-stepped close encounters and collisions - or
    # the video-style recording would show a different history.
    def app_like_steps(s2, pieces, dt=3600.0):
        for _ in range(pieces):               # the same stepping the app uses
            s2.step(dt / s2.substeps_for(dt))
    masses, pos, vel = build_initial_state(specs)
    sim = NBodySystem(masses, pos, vel, radii=radii)
    sim.add_body(M_SUN, sim.pos[earth] + np.array([0.0, 0.6 * AU]),
                 sim.vel[0] + np.array([0.0, -30e3]), estimate_radius(M_SUN))
    app_like_steps(sim, 1500)
    saved = (sim.m.copy(), sim.pos.copy(), sim.vel.copy(), sim.R.copy(), sim.launched.copy(), sim.t)
    app_like_steps(sim, 4000)
    replay = NBodySystem(saved[0], saved[1], saved[2], radii=saved[3])
    replay.launched, replay.t = saved[4].copy(), saved[5]
    app_like_steps(replay, 4000)
    same = (replay.n == sim.n and replay.t == sim.t and np.array_equal(replay.pos, sim.pos)
            and np.array_equal(replay.vel, sim.vel))
    checks.append(("Replay is bit-for-bit identical", same,
                   f"{sim.n} bodies after the encounter, t = {sim.t / DAY:.0f} d"))

    # --- Trajectory preview vs. the real simulation ------------------------
    # Fire a small object past the Sun from 5 AU; after 400 days compare where
    # the full N-body run put it with the Sun-only preview's prediction.
    masses, pos, vel = build_initial_state(specs)
    sim = NBodySystem(masses, pos, vel, radii=radii)
    r0 = np.array([0.0, 5 * AU])
    v0 = np.array([12e3, -14e3])
    obj = sim.add_body(1.0, sim.pos[sun] + r0, sim.vel[sun] + v0, 1.0)
    preview_pts, _ = predict_path(r0, v0, G * M_SUN, 0.0, max_points=200000, max_r=1e3 * AU)
    for _ in range(400 * 24):
        sim.step(3600.0)
    real_r = float(np.hypot(*(sim.pos[obj] - sim.pos[sun])))
    pv = np.array(preview_pts)
    # Closest preview point to the real position (the preview has its own clock).
    gap = float(np.min(np.hypot(*(pv - (sim.pos[obj] - sim.pos[sun])).T)))
    checks.append(("Preview follows real path", gap / real_r < 0.02,
                   f"off by {gap / real_r:.2%} of distance"))

    print(f"Done in {elapsed:.1f} s ({n_steps / elapsed:,.0f} steps/s). "
          f"Sim date: {format_sim_date(n_steps * dt)}\n")
    ok = True
    for label, passed, detail in checks:
        ok &= passed
        print(f"  [{'PASS' if passed else 'FAIL'}] {label:32s} {detail}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


# =============================================================================
# Entry point
# =============================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="N-body Newtonian solar system simulator (Pygame).")
    parser.add_argument("--width", type=int, default=1280, help="window width at 100%% display scaling")
    parser.add_argument("--height", type=int, default=800, help="window height at 100%% display scaling")
    parser.add_argument("--ui-scale", type=float, default=None,
                        help="size multiplier for text and UI (default: your display scaling, "
                             "e.g. 1.5 at 150%%)")
    parser.add_argument("--warp", type=float, default=None,
                        help="starting time warp in days per second (nearest preset is used)")
    parser.add_argument("--no-jit", action="store_true",
                        help="don't use numba even if installed (compare speeds)")
    parser.add_argument("--selftest", action="store_true",
                        help="run a headless physics check instead of opening a window")
    parser.add_argument("--years", type=float, default=10.0,
                        help="years to integrate in --selftest (default 10)")
    parser.add_argument("--frames", type=int, default=0,
                        help="quit after N frames (for automated testing)")
    parser.add_argument("--screenshot", default=None,
                        help="save the last frame to this image file on exit")
    args = parser.parse_args(argv)

    if args.selftest:
        return run_selftest(years=args.years, jit=not args.no_jit)

    if pygame is None:
        print("pygame is not installed. Install it with:  pip install pygame numpy")
        return 1

    print(__doc__.split("6. CONTROLS")[1].split("7. CODE MAP")[0])  # controls to console
    warp = args.warp * DAY if args.warp is not None else None
    app = SolarSystemApp(args.width, args.height, warp_seconds=warp, ui_scale=args.ui_scale,
                         jit=not args.no_jit)
    app.run(max_frames=args.frames, screenshot=args.screenshot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
