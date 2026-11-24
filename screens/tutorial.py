
"""Interactive tutorial with highlighted controls and big arrows."""
from __future__ import annotations

import time
import math
import pygame

from ui import GOLD


class Tutorial:
    def __init__(self, scene):
        self.scene = scene
        self.step = 0

        # (instruction, widget, value to monitor)
        self.steps = [
            (
                "1. CHANGE YOUR SPEED!",
                "f_speed",
                "speed"
            ),
            (
                "2. CHANGE YOUR MASS!",
                "f_mass",
                "mass"
            ),
            (
                "3. CLICK THE MAP TO AIM!",
                "dial",
                "angle"
            ),
            (
                "4. PRESS FIRE TO LAUNCH!",
                "btn_fire",
                "fire"
            ),
        ]

        self.start = self._snapshot()

    def _snapshot(self):
        s = self.scene
        return {
            "speed": s.speed,
            "mass": s.mass,
            "angle": s.angle
        }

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

        # Get the target widget
        rect = getattr(s, widget).rect.inflate(
            ui.px(18),
            ui.px(18)
        )

        # Animated highlight
        pulse = int(time.monotonic() * 4) % 2
        border_width = ui.px(4 + pulse)

        pygame.draw.rect(
            surf,
            GOLD,
            rect,
            border_width,
            border_radius=ui.px(10)
        )

        # Big animated arrow
        bob = math.sin(time.monotonic() * 5) * ui.px(8)

        arrow_x = rect.centerx
        arrow_top = rect.top - ui.px(115) + bob
        arrow_bottom = rect.top - ui.px(30) + bob

        # Arrow shaft
        pygame.draw.line(
            surf,
            GOLD,
            (arrow_x, arrow_top),
            (arrow_x, arrow_bottom),
            ui.px(9)
        )

        # Large arrowhead
        pygame.draw.polygon(
            surf,
            GOLD,
            [
                (arrow_x, arrow_bottom + ui.px(22)),
                (arrow_x - ui.px(24), arrow_bottom - ui.px(5)),
                (arrow_x + ui.px(24), arrow_bottom - ui.px(5))
            ]
        )

        # Main tutorial instruction
        ui.blit(
            surf,
            text,
            (
                s.cam.rect.centerx,
                s.cam.rect.y + ui.px(24)
            ),
            "h1",
            GOLD,
            True,
            "midtop"
        )

        # Progress indicator
        progress = f"STEP {self.step + 1} / {len(self.steps)}"

        ui.blit(
            surf,
            progress,
            (
                s.cam.rect.centerx,
                s.cam.rect.y + ui.px(65)
            ),
            "h2",
            GOLD,
            True,
            "midtop"
        )

        # Keyboard tip
        ui.blit(
        surf,
    "TIP: PRESS SPACEBAR TO FACE FORWARD!",
    (
        s.cam.rect.centerx,
        s.cam.rect.y + ui.px(100)
    ),
    "h2",
    GOLD,
    True,
    "midtop"
)
