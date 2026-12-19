"""Endless mode: the short wait while the first sector of a run is charted.
(Later sectors are built in the background while you play.)
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from ui import ACCENT, BAD, DIM, FAINT, GOLD, TEXT, Button
from screens.base import Scene


class SectorLoadingScene(Scene):
    def __init__(self, app, run):
        super().__init__(app)
        self.run = run
        self.age = 0.0
        rng = np.random.default_rng(7)
        self.stars = rng.uniform(0, 1, (160, 3))
        self.back = Button("BACK", lambda: app.show_levels(), "ghost", hint="Esc")
        self.layout()

    def layout(self):
        ui = self.app.ui
        self.back.rect = pygame.Rect(ui.px(24), ui.px(24), ui.px(120), ui.px(40))

    def handle(self, ev):
        if self.back.handle(ev, self.app):
            return
        if ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
            self.app.show_levels()

    def update(self, dt):
        self.age += dt
        if self.run.error is None and self.run.current is not None and self.age > 0.3:
            self.app.play_endless(self.run)

    def draw(self, surf):
        ui = self.app.ui
        r = surf.get_rect()
        surf.fill((5, 7, 16))
        for x, y, b in self.stars:
            c = int(60 + 140 * b * (0.7 + 0.3 * math.sin(self.age * 2 + 9 * x)))
            surf.set_at((int(x * r.w), int(y * r.h)), (c, c, min(255, c + 30)))
        cx, cy = r.centerx, r.centery - ui.px(30)
        # A shot bending round a dark star while we wait.
        pygame.draw.circle(surf, (0, 0, 0), (cx, cy), ui.px(16))
        pygame.draw.circle(surf, (255, 150, 70), (cx, cy), ui.px(20), 2)
        for k in range(14):
            a = self.age * 2.4 - k * 0.16
            rr = ui.px(52 + 6 * math.sin(a * 0.5))
            p = (cx + rr * math.cos(a), cy + rr * math.sin(a) * 0.55)
            f = 1 - k / 14
            pygame.draw.circle(surf, (int(120 * f + 40), int(200 * f + 30), 255), p, max(1, int(ui.px(4) * f)))
        n = self.run.n
        if self.run.error is not None:
            ui.blit(surf, "COULD NOT CHART THE SECTOR", (cx, cy + ui.px(90)), "h1", BAD, True, "center")
            ui.blit(surf, f"{type(self.run.error).__name__}: {self.run.error}", (cx, cy + ui.px(126)),
                    "small", DIM, anchor="center")
        else:
            dots = "." * (1 + int(self.age * 2) % 3)
            ui.blit(surf, f"CHARTING SECTOR {n}{dots}", (cx, cy + ui.px(90)), "h1", GOLD, True, "center")
            ui.blit(surf, "Placing obstacles round the target, then making sure a shot can get through.",
                    (cx, cy + ui.px(126)), "body", DIM, anchor="center")
            ui.blit(surf, "ENDLESS MODE  -  the real solar system, new gravity every sector",
                    (cx, r.bottom - ui.px(40)), "tiny", FAINT, anchor="center")
        self.back.draw(surf, ui)
