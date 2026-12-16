"""Animated space backdrop for the play screen.

  * a layered, wispy nebula with a faint Milky-Way band and dark dust lanes
  * the nebula slowly breathes between two colour schemes
  * ~150 stars that really twinkle (the bright ones flare with a cross glint)
  * a shooting star every few seconds

Everything heavy is generated once per window size; per frame it is a couple of
blits plus a few hundred tiny draws.  Imports only numpy and pygame.
"""
from __future__ import annotations

import math
import random
import time

import numpy as np
import pygame

# ----------------------------------------------------------------- settings
NEBULA_STRENGTH = 1.0        # 0 = black space, 1 = default, 1.5 = bolder (default is deliberately calm)
COLOR_CYCLE_SECONDS = 70.0   # time for the nebula to drift to the other colours and back
TWINKLE_DENSITY = 9000       # one twinkling star per this many pixels (smaller = more)
SHOOTING_STAR_EVERY = (18.0, 40.0)   # seconds between shooting stars (min, max); None = off

PALETTES = [   # (cloud A, cloud B, accent, milky-way band)
    dict(a=(90, 70, 210), b=(30, 120, 230), c=(20, 170, 170), band=(130, 130, 220)),   # violet / blue / teal
    dict(a=(150, 70, 200), b=(60, 90, 235), c=(200, 110, 140), band=(190, 140, 210)),   # magenta / indigo / ember
]
STAR_COLORS = [(255, 255, 255), (190, 215, 255), (255, 232, 190), (206, 192, 255)]


# ----------------------------------------------------------------- noise
def _fade(t):
    return t * t * (3 - 2 * t)


def smooth_noise(w, h, rng, gw, gh):
    """Soft random pattern 0..1, size (h, w), made of a gw x gh grid of values."""
    g = rng.random((gh + 2, gw + 2))
    ys, xs = np.linspace(0, gh, h, endpoint=False), np.linspace(0, gw, w, endpoint=False)
    y0, x0 = ys.astype(int), xs.astype(int)
    fy, fx = _fade(ys - y0)[:, None], _fade(xs - x0)[None, :]
    a, b = g[y0][:, x0], g[y0][:, x0 + 1]
    c, d = g[y0 + 1][:, x0], g[y0 + 1][:, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def fbm(w, h, rng, base=3, octaves=5):
    """Layers of noise from big blobs to fine wisps (fractal clouds), 0..1."""
    tot, norm = np.zeros((h, w)), 0.0
    for i in range(octaves):
        wt = 0.55 ** i
        tot += wt * smooth_noise(w, h, rng, base * 2 ** i, max(2, int(base * 2 ** i * h / w)))
        norm += wt
    tot /= norm
    return (tot - tot.min()) / max(1e-9, tot.max() - tot.min())      # stretch to the full 0..1


def nebula_small(sw, sh, seed, pal, strength=NEBULA_STRENGTH):
    """The nebula as a small (sh, sw, 3) uint8 array; the caller scales it up."""
    rng = np.random.default_rng(seed)
    u, v = np.linspace(0, 1, sw)[None, :], np.linspace(0, 1, sh)[:, None]
    n1, n2, mix = fbm(sw, sh, rng, 3, 6), fbm(sw, sh, rng, 2, 5), fbm(sw, sh, rng, 2, 3)
    a, b, c, band_col = (np.array(pal[k], float) for k in ("a", "b", "c", "band"))
    wisp = np.clip((n1 - 0.30) * 2.2, 0, 1) ** 1.4                       # bright filaments
    base = a * (1 - mix[..., None]) + b * mix[..., None]
    img = wisp[..., None] * base * (0.55 + 0.9 * n2[..., None])
    img += (np.clip((n2 - 0.50) * 2.6, 0, 1) ** 2)[..., None] * c * 0.8     # second colour
    img += (np.clip((n1 - 0.68) * 3.5, 0, 1) ** 2)[..., None] * 70          # hot cores
    band = np.exp(-(((v - 0.55 - (u - 0.5) * 0.25) / 0.16) ** 2))           # Milky Way
    dust = np.clip((fbm(sw, sh, rng, 4, 5) - 0.5) * 3.2, 0, 1)             # dark lanes
    img += band[..., None] * band_col * (0.18 + 0.55 * n1[..., None]) * (1 - 0.7 * dust[..., None])
    img *= 0.42 * strength
    edge = np.clip(np.sqrt(((u - 0.5) * 1.15) ** 2 + (v - 0.5) ** 2) * 1.55, 0, 1)
    img *= (0.30 + 0.70 * edge ** 1.3)[..., None]            # calm, dark middle; glow gathers at the edges
    return np.clip(img, 0, 255).astype(np.uint8)


def _to_surface(small: np.ndarray, size):
    surf = pygame.surfarray.make_surface(small.swapaxes(0, 1))
    return pygame.transform.smoothscale(surf, size).convert()


# ----------------------------------------------------------------- the backdrop
class SpaceBackground:
    def __init__(self):
        self.size = None
        self.a = self.b = None
        self.twinkle = []
        self.glows = {}
        self.shoot = None
        self.next_shoot = time.monotonic() + 3.0
        self.rng = random.Random(1)

    # -- building (once per window size)
    def _build(self, size):
        w, h = size
        sw, sh = max(32, w // 4), max(32, h // 4)
        self.a = _to_surface(nebula_small(sw, sh, 5, PALETTES[0]), size)
        self.b = _to_surface(nebula_small(sw, sh, 5, PALETTES[1]), size)   # same clouds, other colours
        for layer in (self.a, self.b):                                     # identical faint stars on both
            rng = random.Random(11)
            for _ in range(w * h // 1700):
                x, y = rng.randrange(w), rng.randrange(h)
                band = math.exp(-((y - h * 0.55 - (x - w / 2) * 0.25) / (h * 0.18)) ** 2)
                bri = int(rng.uniform(40, 115) + 100 * band * rng.random())
                tint = rng.choice([(1, 1, 1), (1, 0.92, 0.82), (0.82, 0.9, 1)])
                layer.set_at((x, y), tuple(min(255, int(bri * c)) for c in tint))
        rng = random.Random(3)
        self.twinkle = []
        for _ in range(max(60, w * h // TWINKLE_DENSITY)):
            self.twinkle.append((rng.randrange(6, w - 6), rng.randrange(6, h - 6),
                                 rng.uniform(0, math.tau), rng.uniform(0.6, 2.2),
                                 rng.randrange(len(STAR_COLORS)), rng.random() < 0.08))
        self.glows = {}
        for ci, col in enumerate(STAR_COLORS):                 # 8 brightness levels of a soft glow
            for lv in range(8):
                r = 11
                s = pygame.Surface((2 * r, 2 * r))
                s.fill((0, 0, 0))
                for k in range(r, 0, -1):
                    f = (1 - k / r) ** 2 * (lv + 1) / 8 * 0.6
                    pygame.draw.circle(s, tuple(int(c * f) for c in col), (r, r), k)
                self.glows[(ci, lv)] = s
        self.size = size

    # -- drawing
    def draw(self, surf):
        size = surf.get_size()
        if size != self.size:
            self._build(size)
        t = time.monotonic()
        surf.blit(self.a, (0, 0))
        mixf = 0.5 - 0.5 * math.cos(t * math.tau / COLOR_CYCLE_SECONDS)       # slow colour drift
        self.b.set_alpha(int(255 * mixf))
        surf.blit(self.b, (0, 0))
        for x, y, ph, sp, ci, big in self.twinkle:
            v = (0.5 + 0.5 * math.sin(ph + t * sp)) ** 1.5                     # soft blinking
            col = STAR_COLORS[ci]
            k = 0.40 + 0.60 * v
            c = (int(col[0] * k), int(col[1] * k), int(col[2] * k))
            pygame.draw.circle(surf, c, (x, y), 2 if big and v > 0.55 else 1)
            if big:
                lv = min(7, int(v * 8))
                g = self.glows[(ci, lv)]
                surf.blit(g, (x - g.get_width() // 2, y - g.get_height() // 2),
                          special_flags=pygame.BLEND_RGB_ADD)
                if v > 0.35:                                                   # cross glint
                    L = 3 + int(9 * v)
                    pygame.draw.line(surf, c, (x - L, y), (x + L, y))
                    pygame.draw.line(surf, c, (x, y - L), (x, y + L))
        if SHOOTING_STAR_EVERY:
            self._shooting_star(surf, t)

    def _shooting_star(self, surf, t):
        w, h = self.size
        if self.shoot is None and t >= self.next_shoot:
            sign = self.rng.choice((-1, 1))
            ang = math.radians(self.rng.uniform(18, 48))
            spd = self.rng.uniform(1000, 1500) * w / 1360
            self.shoot = dict(x=self.rng.uniform(0.15, 0.85) * w, y=self.rng.uniform(0.0, 0.35) * h,
                              vx=sign * math.cos(ang) * spd, vy=math.sin(ang) * spd, born=t, life=0.75)
        s = self.shoot
        if s is None:
            return
        age = t - s["born"]
        if age > s["life"]:
            self.shoot = None
            self.next_shoot = t + self.rng.uniform(*SHOOTING_STAR_EVERY)
            return
        hx, hy = s["x"] + s["vx"] * age, s["y"] + s["vy"] * age
        sp = math.hypot(s["vx"], s["vy"])
        ux, uy = s["vx"] / sp, s["vy"] / sp
        tail = 170 * w / 1360
        fade = min(1.0, age / 0.08, (s["life"] - age) / 0.25)
        pts = [(hx - ux * tail * i / 14, hy - uy * tail * i / 14) for i in range(15)]
        x0 = int(max(0, min(p[0] for p in pts) - 6)); x1 = int(min(w, max(p[0] for p in pts) + 6))
        y0 = int(max(0, min(p[1] for p in pts) - 6)); y1 = int(min(h, max(p[1] for p in pts) + 6))
        if x1 <= x0 or y1 <= y0:
            return
        tmp = pygame.Surface((x1 - x0, y1 - y0))
        tmp.fill((0, 0, 0))
        for i in range(14):
            f = (1 - i / 14) * fade
            col = (int(200 * f), int(210 * f), int(235 * f))
            pygame.draw.line(tmp, col, (pts[i][0] - x0, pts[i][1] - y0),
                             (pts[i + 1][0] - x0, pts[i + 1][1] - y0), 3 if i < 4 else 2 if i < 9 else 1)
        pygame.draw.circle(tmp, (int(255 * fade),) * 3, (int(hx - x0), int(hy - y0)), 3)
        surf.blit(tmp, (x0, y0), special_flags=pygame.BLEND_RGB_ADD)
