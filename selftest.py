"""Headless physics checks:  python main.py --selftest
"""
from __future__ import annotations

import math
import time

import numpy as np

from physics import (
    AU,
    BODIES,
    DAY,
    Debris,
    EARTH,
    EPOCH_T,
    Ephemeris,
    Flight,
    G,
    GRAZE_MAX,
    GRAZE_MIN,
    JUPITER,
    MARS,
    MIN_SHOT_DAMAGE,
    MOON,
    Obstacle,
    ObstacleField,
    Planner,
    Prediction,
    SUN,
    ShotCalibrator,
    ShotParams,
    YEAR,
    hitbox_radius,
    launch_states,
    shot_score,
    slug_radius,
)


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

    # Debris: chunks aimed at Mars crash into it, and rewinding brings them back.
    e8 = Ephemeris()
    P8, V8 = e8.state(EPOCH_T)
    deb = Debris.ejecta(e8, EARTH, EPOCH_T, P8[EARTH], V8[EARTH], np.array([1.0, 0.0]), 0.2, seed=3)
    t_hit = 0.2 * DAY
    goal = e8.positions(EPOCH_T + t_hit)[MARS]
    deb.r[:] = goal + np.random.default_rng(4).normal(0, 2e5, deb.r.shape) - np.array([4e9, 0.0])
    deb.v[:] = (goal - deb.r) / t_hit
    start = deb.r.copy()
    while deb.t != EPOCH_T + 2 * t_hit:
        deb.advance_to(EPOCH_T + 2 * t_hit)
    crashed = int((~deb.live).sum())
    while deb.t != EPOCH_T:
        deb.advance_to(EPOCH_T)
    back = float(np.max(np.hypot(*(deb.r - start).T)))
    check("Debris crashes into planets, rewinds back", crashed == len(deb.r) and deb.live.all()
          and back < e8.radius[MARS], f"{crashed}/{len(deb.r)} crashed; rewind error {back / 1e3:.0f} km")

    # FIRE auto-sizes a feather-light hit so it still does >= 5% damage, and
    # leaves a heavy enough shot alone.
    e9 = Ephemeris()
    pl = Planner(e9, MOON, ShotParams(EPOCH_T, 0.0, 12.0e3, 1e12), 30 * DAY, (1e10, 1e28), set_mass=False)
    while not pl.advance(1.0):
        pass
    if pl.success and pl.prediction.kind == "hit":
        cal = ShotCalibrator(e9, MOON, pl.prediction, 30 * DAY, (1e10, 1e28))
        while not cal.advance(1.0):
            pass
        q = cal.prediction
        again = ShotCalibrator(e9, MOON, q, 30 * DAY, (1e10, 1e28))
        check("FIRE calibrates mass to >= 5% damage", q.kind == "hit" and q.damage >= MIN_SHOT_DAMAGE
              and again.done and not again.changed,
              f"{pl.prediction.params.mass:.2g} kg ({pl.prediction.damage:.1e}) -> "
              f"{q.params.mass:.3g} kg ({q.damage:.1%}, {q.zone})")
    else:
        check("FIRE calibrates mass to >= 5% damage", False, "no Moon hit found to calibrate")

    # Endless obstacles: a dark star pulls the shot, a repulsor pushes it, a
    # core swallows it - and the planets never feel any of them.
    def obstacle_run(ob, offset_y, lead=6.0):
        e = Ephemeris()
        H = hitbox_radius(e.radius[MARS], MARS)
        e.obstacles = ObstacleField(MARS, [ob(H)], EPOCH_T)
        P, V = e.state(EPOCH_T)
        O = e.obstacles.positions(P, EPOCH_T)[0]
        u = (P[MARS] - P[SUN]) / np.hypot(*(P[MARS] - P[SUN]))
        side = np.array([-u[1], u[0]])
        start = O - lead * H * side + offset_y * H * u
        fl = Flight(e, EPOCH_T, [start], [V[MARS] + 20e3 * side], 1e6, EPOCH_T + 12 * H / 20e3, MARS)
        while not fl.advance(1.0):
            pass
        bend = float((fl.v[0] - V[MARS]) @ u) if fl.end_reason[0] != 4 else 0.0
        P1 = e.positions(EPOCH_T + 5 * DAY)
        return fl, bend, float(np.max(np.abs(P1 - Ephemeris().positions(EPOCH_T + 5 * DAY))))
    gm = lambda H: 0.1 * H * 20e3 ** 2          # a gentle ~10 degree bend
    # (obstacle 3 hitboxes sunward of Mars; shots cross on its far side from Mars).
    # The Sun bends the shot too: measure against the same shot with gm = 0.
    _, bend_0, _ = obstacle_run(lambda H: Obstacle("well", -3 * H, 0, 0.0), -1.2)
    f_w, bend_w, moved_w = obstacle_run(lambda H: Obstacle("well", -3 * H, 0, gm(H), core=0.2 * H), -1.2)
    f_r, bend_r, moved_r = obstacle_run(lambda H: Obstacle("repulsor", -3 * H, 0, -gm(H), soft=0.5 * H), -1.2)
    bend_w, bend_r = bend_w - bend_0, bend_r - bend_0
    f_s, _, _ = obstacle_run(lambda H: Obstacle("well", -3 * H, 0, gm(H), core=0.2 * H), 0.0, lead=1.0)
    check("Obstacles bend the shot, not the planets",
          bend_w > 1e3 and bend_r < -1e3 and f_s.end_reason[0] == 4 and moved_w == 0 and moved_r == 0,
          f"dark star {bend_w / 1e3:+.1f} km/s, repulsor {bend_r / 1e3:+.1f} km/s, "
          f"head-on: {'swallowed' if f_s.end_reason[0] == 4 else 'missed the core'}")

    check("Score: lighter and slower = more",
          shot_score(1e30, 1e20, 20e3) > shot_score(1e30, 1e21, 20e3) > shot_score(1e30, 1e21, 40e3))

    width = max(len(c[0]) for c in checks)
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<{width}}  {detail}")
    passed = all(c[1] for c in checks)
    print("\nAll checks passed." if passed else "\nSome checks FAILED.")
    return 0 if passed else 1