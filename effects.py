"""Explosions and big on-screen banners.
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from ui import BG, TEXT, UI, fblits, lerp_color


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
        fade = (1 - frac) ** 1.5
        cols = (self.col[alive] * fade[:, None] + np.array(BG) * (1 - fade[:, None])).astype(int).tolist()
        head = np.array([ax, ay]) + self.p[alive]
        # Sparks: a streak along the direction of flight, shrinking as they slow.
        tail = head - self.v[alive] * 0.03
        w = np.maximum(1, np.rint(self.size[alive] * (1.1 - 0.7 * frac))).astype(int).tolist()
        head_i = np.rint(head).astype(int).tolist()
        tail_i = np.rint(tail).astype(int).tolist()
        line = pygame.draw.line
        for c, a, b, wi in zip(cols, tail_i, head_i, w):
            line(surf, c, a, b, wi)
        # A soft glow on the young, bright ones (additive).
        young = np.flatnonzero(frac < 0.35)
        if young.size:
            g = Explosion._spark_glow(self.ui.px(7))
            half = g.get_width() // 2
            fblits(surf, [(g, (head_i[i][0] - half, head_i[i][1] - half)) for i in young.tolist()],
                   pygame.BLEND_RGB_ADD)

    _glow_cache: dict = {}

    @staticmethod
    def _spark_glow(r: int) -> pygame.Surface:
        g = Explosion._glow_cache.get(r)
        if g is None:
            g = pygame.Surface((r * 2, r * 2))
            g.fill((0, 0, 0))
            for k in range(r, 0, -1):
                f = (1 - k / r) ** 2 * 0.35
                pygame.draw.circle(g, (int(255 * f), int(190 * f), int(110 * f)), (r, r), k)
            Explosion._glow_cache[r] = g
        return g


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