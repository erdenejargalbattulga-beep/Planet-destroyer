"""Game feel: the glowing comet shot, shockwave rings, floating callouts and
cracks on damaged planets.  Pure drawing helpers - no game rules here.

Sits between effects and screens in the import chain:
  physics -> levels -> saves / sounds -> ui -> effects -> juice -> screens
"""
from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Tuple

import numpy as np
import pygame

from ui import BG, UI, fblits, lerp_color


# =============================================================================
# Soft glow sprites (cached)
# =============================================================================

_GLOWS: Dict[Tuple[int, tuple], pygame.Surface] = {}


def glow(radius: int, color) -> pygame.Surface:
    """A soft radial glow, additive-blend friendly."""
    radius = max(2, int(radius))
    key = (radius, tuple(int(c) for c in color))
    s = _GLOWS.get(key)
    if s is None:
        if len(_GLOWS) > 256:
            _GLOWS.clear()
        # Additive blending ignores alpha, so the fade is baked into the colour
        # (black adds nothing).
        s = pygame.Surface((radius * 2, radius * 2))
        s.fill((0, 0, 0))
        for k in range(radius, 0, -max(1, radius // 12)):
            f = (1 - k / radius) ** 2 * 0.9
            pygame.draw.circle(s, tuple(int(c * f) for c in key[1]), (radius, radius), k)
        _GLOWS[key] = s
    return s


def blit_glow(surf, center, radius, color):
    g = glow(radius, color)
    surf.blit(g, g.get_rect(center=(int(center[0]), int(center[1]))), special_flags=pygame.BLEND_RGB_ADD)


_VIGNETTES: Dict[Tuple[int, int], pygame.Surface] = {}


def draw_vignette(surf, center, strength: float):
    """Darken the screen away from `center` (screen px), leaving a clear
    middle: the slow-motion spotlight.  strength 0..1.  The mask is built once
    per window size (twice the window, so it can be centred anywhere)."""
    if strength <= 0.01:
        return
    w, h = surf.get_size()
    mask = _VIGNETTES.get((w, h))
    if mask is None:
        _VIGNETTES.clear()
        sw, sh = max(8, w // 4), max(8, h // 4)            # built small, smoothed up
        ys, xs = np.mgrid[0:sh, 0:sw].astype(float)
        d = np.hypot((xs + 0.5) / sw - 0.5, (ys + 0.5) / sh - 0.5) * 2.0   # 0 middle .. ~1.41 corner
        d = d * np.hypot(w, h) / max(1, min(w, h)) / 1.25  # a round hole whatever the aspect
        f = np.clip((d - 0.28) / 0.55, 0.0, 1.0)
        alpha = (255 * (f * f * (3 - 2 * f))).astype(np.uint8)
        small = pygame.Surface((sw, sh), pygame.SRCALPHA)
        small.fill((0, 0, 0, 255))
        pygame.surfarray.pixels_alpha(small)[:] = alpha.T
        mask = pygame.transform.smoothscale(small, (2 * w, 2 * h))
        _VIGNETTES[(w, h)] = mask
    mask.set_alpha(int(255 * min(1.0, strength)))
    cx = min(max(int(center[0]), 0), w)
    cy = min(max(int(center[1]), 0), h)
    surf.blit(mask, (cx - w, cy - h))


# =============================================================================
# The shot: a comet head and tail that heat up with speed
# =============================================================================

COOL = (120, 190, 255)
WARM = (255, 200, 110)
HOT = (255, 250, 235)


def heat_color(f: float):
    """f in 0..1: blue-white -> orange -> white-hot."""
    f = min(1.0, max(0.0, f))
    if f < 0.5:
        return lerp_color(COOL, WARM, f * 2)
    return lerp_color(WARM, HOT, (f - 0.5) * 2)


def draw_comet(surf, ui: UI, pts: np.ndarray, heat: float):
    """pts: screen positions of the shot, newest first (head at pts[0])."""
    if len(pts) < 1:
        return
    col = heat_color(heat)
    n = len(pts)
    for i in range(n - 1, 0, -1):
        f = 1 - i / n
        c = lerp_color(BG, col, f * 0.95)
        w = max(1, int(ui.px(1 + 7 * f * (0.6 + 0.4 * heat))))
        pygame.draw.line(surf, c, (int(pts[i][0]), int(pts[i][1])), (int(pts[i - 1][0]), int(pts[i - 1][1])), w)
    hx, hy = pts[0]
    blit_glow(surf, (hx, hy), ui.px(22 + 14 * heat), tuple(int(c * 0.75) for c in col))
    pygame.draw.circle(surf, col, (int(hx), int(hy)), ui.px(6))
    pygame.draw.circle(surf, (255, 255, 255), (int(hx), int(hy)), ui.px(3))


# =============================================================================
# World-anchored effects: shockwave rings and floating callouts
# =============================================================================

class Shockwave:
    """An expanding ring (screen px) anchored to a moving world point."""

    def __init__(self, anchor: Callable[[], np.ndarray], color, max_r: float, dur: float = 0.6,
                 width: float = 4.0):
        self.anchor, self.color, self.max_r, self.dur, self.width = anchor, color, max_r, dur, width
        self.age = 0.0

    @property
    def done(self) -> bool:
        return self.age >= self.dur

    def update(self, dt):
        self.age += dt

    def draw(self, surf, cam, ui: UI):
        f = min(1.0, self.age / self.dur)
        c = cam.to_screen(self.anchor())
        r = int(ui.px(6) + self.max_r * (1 - (1 - f) ** 3))
        w = max(1, int(ui.px(self.width) * (1 - f) + 1))
        pygame.draw.circle(surf, lerp_color(self.color, BG, f), (int(c[0]), int(c[1])), r, w)


class FloatText:
    """A word or number that pops up at a world point, rises and fades."""

    def __init__(self, text: str, anchor: Callable[[], np.ndarray], color, size: str = "h1",
                 dur: float = 1.8, rise: float = 60.0):
        self.text, self.anchor, self.color, self.size = text, anchor, color, size
        self.dur, self.rise = dur, rise
        self.age = 0.0

    @property
    def done(self) -> bool:
        return self.age >= self.dur

    def update(self, dt):
        self.age += dt

    def draw(self, surf, cam, ui: UI):
        f = self.age / self.dur
        a = min(1.0, self.age / 0.12, (1 - f) / 0.35)
        if a <= 0:
            return
        c = cam.to_screen(self.anchor())
        img = ui.text(self.text, self.size, lerp_color(BG, self.color, a), True)
        pop = 1.0 + 0.6 * max(0.0, 1 - self.age / 0.18)          # pops in big, settles
        if pop > 1.01:
            img = pygame.transform.smoothscale(img, (int(img.get_width() * pop), int(img.get_height() * pop)))
        y = c[1] - ui.px(28) - ui.px(self.rise) * (1 - (1 - f) ** 2)
        surf.blit(img, img.get_rect(center=(int(c[0]), int(y))))


# =============================================================================
# Damage on a planet: cracks and a scorched side
# =============================================================================

def draw_damage(surf, ui: UI, center, radius: float, damage: float, seed: int, toward=(0.0, 1.0)):
    """damage 0..1.  Cracks spread from the impact side; the planet darkens."""
    if damage <= 0.01 or radius < 5:
        return
    cx, cy = center
    rng = np.random.default_rng(seed)
    # Scorch: a dark disc offset toward the impact side.
    tx, ty = toward
    n = math.hypot(tx, ty) or 1.0
    tx, ty = tx / n, ty / n
    scorch = pygame.Surface((int(radius * 2 + 2), int(radius * 2 + 2)), pygame.SRCALPHA)
    a = int(150 * min(1.0, damage * 1.3))
    pygame.draw.circle(scorch, (20, 10, 8, a), (int(radius + 1 + tx * radius * 0.35),
                                                int(radius + 1 + ty * radius * 0.35)), int(radius * 0.8))
    mask = pygame.Surface(scorch.get_size(), pygame.SRCALPHA)
    pygame.draw.circle(mask, (255, 255, 255, 255), (int(radius + 1), int(radius + 1)), int(radius))
    scorch.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
    surf.blit(scorch, (int(cx - radius - 1), int(cy - radius - 1)))
    # Cracks: glowing lava lines from the impact point.
    n_cracks = 2 + int(damage * 10)
    start = (cx + tx * radius * 0.6, cy + ty * radius * 0.6)
    for k in range(n_cracks):
        ang = math.atan2(-ty, -tx) + rng.uniform(-1.3, 1.3)
        length = radius * rng.uniform(0.5, 1.4) * (0.5 + damage)
        x, y = start
        pts = [(x, y)]
        steps = 5
        for _ in range(steps):
            ang += rng.uniform(-0.6, 0.6)
            x += math.cos(ang) * length / steps
            y += math.sin(ang) * length / steps
            if math.hypot(x - cx, y - cy) > radius * 0.96:
                break
            pts.append((x, y))
        if len(pts) > 1:
            pygame.draw.lines(surf, (30, 14, 10), False, pts, max(2, ui.px(3)))
            pygame.draw.lines(surf, (255, 120, 40), False, pts, max(1, ui.px(1)))


# =============================================================================
# Debris: tumbling, lit rock sprites instead of dots
# =============================================================================

class DebrisLook:
    """How one debris cloud is drawn.

    Each chunk gets a size from a power law (lots of grit, a few real
    boulders), one of a handful of irregular rock outlines, its own shade
    and a spin.  Sprites are rendered once at 4x and smoothed down (soft
    edges), lit from a fixed side so the rocks read as tumbling as they
    turn, and cached.  Fresh chunks glow molten and cool over a few seconds;
    the bigger ones drag a fading dust tail.  Everything visible is blitted
    in one batch, so a full cloud costs a few milliseconds."""

    N_SHAPES = 7
    N_ANGLES = 24
    SHADES = (0.55, 0.7, 0.85, 1.0)
    COOL_TIME = 3.0                       # seconds for fresh debris to cool down

    _sprites: Dict[tuple, pygame.Surface] = {}
    _outlines: Dict[int, np.ndarray] = {}

    def __init__(self, n: int, color, seed: int):
        rng = np.random.default_rng(seed)
        self.n = n
        self.color = tuple(int(c) for c in color)
        # Power law: size ~ u^-1 -> most chunks 1-3 px grit, a few boulders up to ~12 px.
        self.size = np.clip(1.4 * rng.uniform(0.11, 1.0, n) ** -1.0, 1.0, 12.0)
        self.shape = rng.integers(0, self.N_SHAPES, n)
        self.shade = rng.integers(0, len(self.SHADES), n)
        self.spin = rng.normal(0.0, 2.2, n) / np.sqrt(self.size)     # big rocks turn slower
        self.phase = rng.uniform(0, 2 * math.pi, n)
        self.cool = rng.uniform(0.6, 1.4, n)                        # small bits cool faster
        self.cool *= np.sqrt(self.size / 3.0).clip(0.6, 1.5)

    # ----------------------------------------------------------- sprites

    @classmethod
    def _outline(cls, shape: int) -> np.ndarray:
        pts = cls._outlines.get(shape)
        if pts is None:
            rng = np.random.default_rng(1000 + shape)
            m = int(rng.integers(6, 10))
            ang = np.sort(rng.uniform(0, 2 * math.pi, m))
            rad = rng.uniform(0.62, 1.0, m)
            pts = np.stack([np.cos(ang) * rad, np.sin(ang) * rad], axis=1)
            cls._outlines[shape] = pts
        return pts

    DIMS = 5                              # fade levels: 0 = full, DIMS = gone

    @classmethod
    def _sprite(cls, shape: int, px: int, shade: int, angle: int, color, dim: int = 0) -> pygame.Surface:
        key = (shape, px, shade, angle, color, dim)
        s = cls._sprites.get(key)
        if s is not None:
            return s
        if len(cls._sprites) > 6000:
            cls._sprites.clear()
        k = 4                                                   # supersampling
        size = px * 2 + 2
        big = pygame.Surface((size * k, size * k), pygame.SRCALPHA)
        c = size * k / 2
        rock = lerp_color((58, 52, 50), color, 0.55)            # rock: the planet's tint, darker
        f = cls.SHADES[shade]
        keep = 1.0 - dim / cls.DIMS
        base = tuple(int(x * f) for x in rock)
        lit = lerp_color(BG, lerp_color(base, (255, 245, 230), 0.35), keep)
        dark = lerp_color(BG, tuple(int(x * 0.45) for x in base), keep)
        base = lerp_color(BG, base, keep)
        if px <= 1:
            pygame.draw.circle(big, base, (c, c), k * 1.1)
        else:
            th = 2 * math.pi * angle / cls.N_ANGLES
            rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
            pts = cls._outline(shape) @ rot.T * (px * k)
            poly = [(c + x, c + y) for x, y in pts]
            pygame.draw.polygon(big, dark, poly)                # rim / shadow side
            inner = [(c + x * 0.82 - px * k * 0.08, c + y * 0.82 - px * k * 0.08) for x, y in pts]
            pygame.draw.polygon(big, base, inner)
            hi = [(c + x * 0.45 - px * k * 0.28, c + y * 0.45 - px * k * 0.28) for x, y in pts]
            pygame.draw.polygon(big, lit, hi)                   # lit from the upper left
        s = pygame.transform.smoothscale(big, (size, size))
        cls._sprites[key] = s
        return s

    # ----------------------------------------------------------- drawing

    def draw(self, surf, ui: UI, cam, debris, now: float, fade: float = 1.0):
        """A physics debris cloud (world positions); fade 1 = solid, 0 = gone."""
        live = debris.live
        if not live.any() or fade <= 0.02:
            return
        pts = cam.to_screen(debris.r[live])
        idx = np.flatnonzero(live)
        heat = np.clip(1.0 - (now - debris.born) / (self.COOL_TIME * self.cool[idx]), 0.0, 1.0)
        tails = (debris.v[idx] - debris.centre_v) * cam.scale * 0.6 * 86400.0
        tails[:, 1] = -tails[:, 1]
        self.render(surf, ui, pts, idx, tails, heat, np.full(idx.size, fade), now)

    def render(self, surf, ui: UI, pts, idx, tails, heat, fade, now: float):
        """Draw chunks idx at screen points pts, with tail vectors (px, pointing
        the way they move), heat 0..1 and fade 0..1 per chunk."""
        w, h = surf.get_size()
        on = ((pts[:, 0] > -20) & (pts[:, 0] < w + 20) & (pts[:, 1] > -20) & (pts[:, 1] < h + 20)
              & (fade > 0.02))
        if not on.any():
            return
        pts, idx, tails, heat, fade = pts[on], idx[on], tails[on], heat[on], fade[on]
        size = self.size[idx] * ui.scale * (0.35 + 0.65 * fade)            # fading rocks shrink
        px = np.clip(np.rint(size), 1, 16).astype(int)
        dim = np.clip(np.rint((1 - fade) * self.DIMS), 0, self.DIMS - 1).astype(int)
        heat = heat * fade

        # Dust tails for the bigger or still-hot chunks (the grit would just be
        # noise).  Positions and colours are worked out in bulk; heat and fade
        # are binned so colours cache.
        rel = np.array(tails, dtype=float)
        L = np.hypot(*rel.T)
        cap = ui.px(34)
        rel *= np.minimum(1.0, cap / np.maximum(L, 1e-9))[:, None]
        hbin = np.rint(heat * 8).astype(int)
        tail = np.flatnonzero(((size >= 3.0) | (heat > 0.25)) & (np.minimum(L, cap) > 3))
        if tail.size:
            # A tail tapers and fades in four pieces, thickest at the rock.
            fr = np.array([1.0, 0.7, 0.45, 0.2, 0.0])
            ends = np.rint(pts[tail][None, :, :] - fr[:, None, None] * rel[tail][None, :, :]).astype(int).tolist()
            looks = ((0.10, 0.25), (0.2, 0.4), (0.32, 0.6), (0.45, 0.8))
            widths = [np.maximum(1, np.rint(px[tail] * 0.55 * wf)).astype(int).tolist() for _, wf in looks]
            fb = np.rint(fade[tail] * 4).astype(int).tolist()
            cols = [[self._tail_color(int(hb), a * f / 4) for hb, f in zip(hbin[tail].tolist(), fb)]
                    for a, _ in looks]
            line = pygame.draw.line
            for m in range(tail.size):
                for k in range(4):
                    line(surf, cols[k][m], ends[k][m], ends[k + 1][m], widths[k][m])

        # Molten glow under the hot ones (additive), in a few cached levels.
        hot = np.flatnonzero(heat > 0.05)
        if hot.size:
            gl = np.rint(heat[hot] * 6).astype(int)
            gr = (px[hot] * 3 + 4).astype(int)
            pos = np.rint(pts[hot] - gr[:, None]).astype(int).tolist()
            fblits(surf, [(self._glow(int(r), int(lv)), q) for r, lv, q in zip(gr, gl, pos)],
                   pygame.BLEND_RGB_ADD)

        # The rocks: tumbling sprites, all in one batch.
        ang = ((self.phase[idx] + self.spin[idx] * now) / (2 * math.pi) * self.N_ANGLES).astype(int) % self.N_ANGLES
        pos = np.rint(pts - (px + 1)[:, None]).astype(int).tolist()
        sprite, color = self._sprite, self.color
        fblits(surf, [(sprite(sh, p_, sd, a_, color, dm), q) for sh, p_, sd, a_, dm, q in
                      zip(self.shape[idx].tolist(), px.tolist(), self.shade[idx].tolist(), ang.tolist(),
                          dim.tolist(), pos)])

        # Still-glowing cores on top: a bright ember dot that fades as it cools.
        core = np.flatnonzero(heat > 0.35)
        if core.size:
            cpos = np.rint(pts[core]).astype(int).tolist()
            crad = np.maximum(1, (px[core] * 0.45 * heat[core]).astype(int)).tolist()
            for q, r_, hb in zip(cpos, crad, hbin[core].tolist()):
                pygame.draw.circle(surf, self._ember_color(hb), q, r_)

    _colors: Dict[tuple, tuple] = {}

    def _tail_color(self, hb: int, a: float):
        key = ("tail", self.color, hb, a)
        c = self._colors.get(key)
        if c is None:
            rock = lerp_color((58, 52, 50), self.color, 0.55)
            c = lerp_color(BG, lerp_color(rock, (255, 150, 60), hb / 8), a)
            self._colors[key] = c
        return c

    def _ember_color(self, hb: int):
        key = ("ember", hb)
        c = self._colors.get(key)
        if c is None:
            c = heat_color(0.4 + 0.6 * hb / 8)
            self._colors[key] = c
        return c

    _glows: Dict[tuple, pygame.Surface] = {}

    def _glow(self, r: int, lvl: int) -> pygame.Surface:
        key = (r, lvl)
        g = self._glows.get(key)
        if g is None:
            h = lvl / 6
            g = glow(r, tuple(int(c * h) for c in heat_color(0.25 + 0.5 * h)))
            self._glows[key] = g
        return g


class RockBurst:
    """Chunks blasted off a planet that survives a hit: a violent spray of
    tumbling rocks (screen space, anchored to the moving planet) that bursts
    out fast, slows, cools, shrinks and is gone within LIFE seconds - well
    before the next shot is aimed."""

    LIFE = (1.2, 2.6)

    def __init__(self, ui: UI, color, anchor: Callable[[], np.ndarray], toward, damage: float, seed: int):
        rng = np.random.default_rng(seed)
        damage = min(1.0, max(0.0, damage))
        n = int(70 + 190 * damage)
        tx, ty = float(toward[0]), float(toward[1])
        base = math.atan2(ty, tx) if tx or ty else rng.uniform(0, 2 * math.pi)
        cone = rng.random(n) < 0.75                          # most of it out of the crater side
        ang = np.where(cone, base + rng.normal(0, 0.5, n), rng.uniform(0, 2 * math.pi, n))
        u = np.stack([np.cos(ang), np.sin(ang)], axis=1)
        top = (700 + 900 * damage) * ui.scale                # px/s: violent
        spd = top * rng.uniform(0.15, 1.0, n) ** 0.7
        self.look = DebrisLook(n, color, seed)
        spd /= np.sqrt(self.look.size / 2.0).clip(1.0, 2.2)   # boulders fly slower than grit
        self.p = u * rng.uniform(2, 12, n)[:, None] * ui.scale
        self.v = u * spd[:, None]
        self.life = rng.uniform(*self.LIFE, n)
        self.anchor = anchor
        self.age = 0.0
        self.idx = np.arange(n)

    @property
    def done(self) -> bool:
        return self.age >= float(self.life.max())

    def update(self, dt: float):
        self.age += dt
        self.p += self.v * dt
        self.v *= math.exp(-2.6 * dt)                        # air-less, but it reads as a burst

    def draw(self, surf, cam, ui: UI):
        f = self.age / self.life
        alive = f < 1.0
        if not alive.any():
            return
        c = cam.to_screen(self.anchor())
        pts = c[None, :] + self.p[alive]
        fa = f[alive]
        heat = np.clip(1.0 - self.age / (1.1 * self.look.cool[alive]), 0.0, 1.0)
        fade = np.clip((1.0 - fa) / 0.45, 0.0, 1.0)          # solid, then fades over its last 45%
        self.look.render(surf, ui, pts, self.idx[alive], self.v[alive] * 0.045, heat, fade,
                         time.monotonic())


# =============================================================================
# Screen-space juice: score gems, integrity chunks, the combo meter
# =============================================================================

class ScoreGem:
    """A shard that bursts out of a broken planet and streaks into the score
    counter.  Screen space.  `on_arrive` fires once when it lands."""

    def __init__(self, start, end, color, delay: float, on_arrive: Callable[[], None], seed: int):
        rng = np.random.default_rng(seed)
        self.p0 = np.array(start, dtype=float)
        self.p2 = np.array(end, dtype=float)
        burst = rng.normal(0, 1, 2)
        burst *= rng.uniform(90, 220) / (np.hypot(*burst) or 1.0)
        self.p1 = self.p0 + burst                            # flung out first, then pulled in
        self.color = color
        self.delay = delay
        self.dur = rng.uniform(0.55, 0.85)
        self.age = 0.0
        self.on_arrive = on_arrive
        self.arrived = False
        self.trail: List[np.ndarray] = []

    @property
    def done(self) -> bool:
        return self.arrived and self.age > self.delay + self.dur + 0.15

    def _at(self, f: float) -> np.ndarray:
        f = f ** 1.6                                         # speeds up into the counter
        return (1 - f) ** 2 * self.p0 + 2 * (1 - f) * f * self.p1 + f * f * self.p2

    def update(self, dt: float):
        self.age += dt
        f = (self.age - self.delay) / self.dur
        if f >= 1.0 and not self.arrived:
            self.arrived = True
            self.on_arrive()
        if 0 <= f <= 1:
            self.trail.append(self._at(f))
            self.trail = self.trail[-7:]

    def draw(self, surf, ui: UI):
        f = (self.age - self.delay) / self.dur
        if f < 0 or self.arrived:
            return
        for k, p in enumerate(self.trail):
            a = (k + 1) / len(self.trail)
            pygame.draw.circle(surf, lerp_color(BG, self.color, a * 0.7), (int(p[0]), int(p[1])),
                               max(1, int(ui.px(3) * a)))
        p = self._at(min(1.0, f))
        r = ui.px(5)
        x, y = int(p[0]), int(p[1])
        blit_glow(surf, (x, y), ui.px(14), lerp_color((0, 0, 0), self.color, 0.6))
        pygame.draw.polygon(surf, lerp_color(self.color, (255, 255, 255), 0.5),
                            [(x, y - r), (x + r, y), (x, y + r), (x - r, y)])


class BarChunks:
    """Bits of an integrity bar breaking off and falling away (screen space)."""

    def __init__(self, rect: pygame.Rect, color, seed: int):
        rng = np.random.default_rng(seed)
        n = max(3, min(18, rect.w // 5))
        xs = rng.uniform(rect.left, rect.right, n)
        self.p = np.stack([xs, rng.uniform(rect.top, rect.bottom, n)], axis=1)
        self.v = np.stack([rng.normal(0, 70, n), rng.uniform(-220, -80, n)], axis=1)
        self.size = rng.uniform(0.6, 1.0, n) * max(3, rect.h)
        self.spin = rng.uniform(-1, 1, n)
        self.color = color
        self.age, self.dur = 0.0, 0.9

    @property
    def done(self) -> bool:
        return self.age >= self.dur

    def update(self, dt: float):
        self.age += dt
        self.v[:, 1] += 900 * dt
        self.p += self.v * dt

    def draw(self, surf, ui: UI):
        a = 1 - self.age / self.dur
        col = lerp_color(BG, self.color, a)
        for (x, y), s, sp in zip(self.p, self.size, self.spin):
            w = max(2, int(s * (0.6 + 0.4 * abs(math.sin(sp * self.age * 9)))))
            pygame.draw.rect(surf, col, pygame.Rect(int(x), int(y), w, max(2, int(s * 0.7))))


def combo_color(combo: int):
    """Cool blue -> gold -> white-hot as the combo climbs."""
    return heat_color(min(1.0, combo / 6.0))


def draw_combo_meter(surf, ui: UI, rect: pygame.Rect, combo: int, mult: float, now: float, kick: float):
    """The combo badge: a bar that heats up and flickers, and a big multiplier."""
    col = combo_color(combo)
    flick = 0.85 + 0.15 * math.sin(now * (8 + combo * 2)) if combo else 1.0
    if combo:
        blit_glow(surf, rect.center, int(rect.w * 0.6 * (1 + 0.3 * kick)),
                  lerp_color((0, 0, 0), col, 0.35 * flick))
    pygame.draw.rect(surf, (24, 28, 52), rect, border_radius=ui.px(6))
    fill = rect.copy()
    fill.w = int(rect.w * min(1.0, combo / 7.0))
    if fill.w > 0:
        pygame.draw.rect(surf, lerp_color(BG, col, flick), fill, border_radius=ui.px(6))
    pygame.draw.rect(surf, lerp_color(BG, col, 0.8), rect, 1, border_radius=ui.px(6))
    text = f"COMBO x{mult:g}" if combo else "COMBO"
    img = ui.text(text, "small", (255, 255, 255) if combo else (120, 130, 160), True)
    if kick > 0.01:
        k = 1 + 0.5 * kick
        img = pygame.transform.smoothscale(img, (int(img.get_width() * k), int(img.get_height() * k)))
    surf.blit(img, img.get_rect(center=rect.center))
