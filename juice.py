"""Game feel: the glowing comet shot, shockwave rings, floating callouts and
cracks on damaged planets.  Pure drawing helpers - no game rules here.

Sits between effects and screens in the import chain:
  physics -> levels -> saves / sounds -> ui -> effects -> juice -> screens
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Tuple

import numpy as np
import pygame

from ui import BG, UI, lerp_color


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
