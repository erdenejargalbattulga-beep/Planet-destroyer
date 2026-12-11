"""Explosions and big on-screen banners.
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from ui import BG, TEXT, UI, lerp_color


# =============================================================================
# Visual effects
# =============================================================================

class Explosion:
    """Screen-space burst anchored to a world point that keeps moving
    (the centre of mass of the debris)."""

    # (particles, top speed px/s, longest life s, shockwave ring radius px)
    SIZES = {"big": (320, 560, 2.8, 420), "medium": (200, 380, 1.9, 190), "small": (60, 180, 1.0, 0)}

    def __init__(self, ui: UI, color, big=True, seed: int = 1):
        """big: True / False, or one of "big", "medium", "small"."""
        rng = np.random.default_rng(seed)
        kind = big if isinstance(big, str) else ("big" if big else "small")
        n, top, life, ring = self.SIZES[kind]
        self.ring = ring
        ang = rng.uniform(0, 2 * math.pi, n)
        spd = rng.uniform(40, top, n) * ui.scale
        self.v = np.stack([np.cos(ang), np.sin(ang)], 1) * spd[:, None]
        self.p = np.zeros((n, 2))
        self.life = rng.uniform(0.8, life, n)
        self.age = 0.0
        self.size = rng.uniform(1.0, 3.2, n) * ui.scale
        hot = np.array([[255, 250, 220], [255, 200, 90], [255, 120, 40]])
        pick = rng.integers(0, 3, n)
        base = np.array(color, dtype=float)
        mix = rng.uniform(0, 1, n)[:, None]
        self.col = hot[pick] * (1 - mix * 0.6) + base * mix * 0.6
        self.big = kind == "big"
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
        ring_t = 1.8 if self.big else 1.1
        if self.ring and self.age < ring_t:      # shockwave ring
            f = self.age / ring_t
            r = int(ui.px(10) + ui.px(self.ring) * (1 - (1 - f) ** 2))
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
        # The title slams in: starts big and snaps down to size.
        pop = 1.0 + 0.8 * max(0.0, 1 - self.age / 0.2) ** 2
        img = ui.text(self.title, "big", col, True)
        if pop > 1.01:
            img = pygame.transform.smoothscale(img, (int(img.get_width() * pop), int(img.get_height() * pop)))
        surf.blit(img, img.get_rect(center=(int(center[0]), int(center[1]))))
        if self.sub:
            ui.blit(surf, self.sub, (center[0], center[1] + ui.px(36)), "h2",
                    lerp_color(BG, TEXT, a), anchor="center")