"""A step-by-step guide shown on the first level."""
from __future__ import annotations

import time

import pygame

from ui import GOLD


class Tutorial:
    def __init__(self, scene):
        self.scene = scene            # the PlayScene
        self.step = 0
        # (text, which widget to highlight, which value must change)
        self.steps = [
            ("1. Set the SPEED of your shot", "f_speed", "speed"),
            ("2. Set the MASS of your shot", "f_mass", "mass"),
            ("3. Click on the map to AIM", "dial", "angle"),
            ("4. Press FIRE!", "btn_fire", "fire"),
        ]
        self.start = self._snapshot()

    def _snapshot(self):
        s = self.scene
        return {"speed": s.speed, "mass": s.mass, "angle": s.angle}

    def update(self):
        if self.step >= len(self.steps):
            return
        s = self.scene
        key = self.steps[self.step][2]
        if key == "fire":
            done = s.state != "aim"
        else:
            done = getattr(s, key) != self.start[key]
        if done:
            self.step += 1
            self.start = self._snapshot()

    def draw(self, surf):
        if self.step >= len(self.steps):
            return
        s = self.scene
        ui = s.app.ui
        text, widget, _ = self.steps[self.step]
        rect = getattr(s, widget).rect.inflate(ui.px(14), ui.px(14))
        width = ui.px(3 + int(2 * (time.monotonic() * 3 % 2 > 1)))
        pygame.draw.rect(surf, GOLD, rect, width, border_radius=ui.px(8))
        ui.blit(surf, text, (s.cam.rect.centerx, s.cam.rect.y + ui.px(24)),
                "h1", GOLD, True, "midtop")