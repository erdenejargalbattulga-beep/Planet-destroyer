"""The help overlay: shows the How to Play picture."""
from __future__ import annotations

import math
import os
import time
import pygame

IMG_PATH = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "assets", "how_to_play.png"))
MIN_READ = 3.0


class HelpOverlay:
    def __init__(self, app, lock=False):
        self.app = app
        self.t0 = time.monotonic()
        self.min_read = MIN_READ if lock else 0.0
        self.image = None
        self._scaled = None
        self._scaled_for = None
        try:
            self.image = pygame.image.load(IMG_PATH).convert()
        except Exception as exc:
            print("HELP IMAGE ERROR:", exc)
            print("Looking for:", IMG_PATH)
            self.image = None

    def close(self):
        self.app.help = None

    def handle(self, ev):
        if time.monotonic() - self.t0 < self.min_read:
            return
        if ev.type == pygame.KEYDOWN and ev.key in (
                pygame.K_ESCAPE, pygame.K_h, pygame.K_RETURN, pygame.K_SPACE):
            self.close()
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            self.close()

    def draw(self, surf):
        ui = self.app.ui
        w, h = surf.get_size()
        surf.fill((5, 7, 16))                  # opaque backdrop (no new full-screen surface every frame)

        if self.image is None:
            ui.blit(surf, "Help picture not found: assets/how_to_play.png",
                            (w // 2, h // 2), "h2", (228, 233, 246), anchor="center")
            return

        if self._scaled_for != (w, h):         # rescale only when the window changes
            iw, ih = self.image.get_size()
            k = min(w / iw, h / ih)
            self._scaled = pygame.transform.smoothscale(
                self.image, (int(iw * k), int(ih * k)))
            self._scaled_for = (w, h)
        sw, sh = self._scaled.get_size()
        surf.blit(self._scaled, ((w - sw) // 2, (h - sh) // 2))  

        ui = self.app.ui
        left = self.min_read - (time.monotonic() - self.t0)
        if self.min_read > 0:
            pulse = 0.5 + 0.5 * math.sin(time.monotonic() * 6)
            box = pygame.Rect(0, 0, ui.px(620), ui.px(84))
            box.midtop = (w // 2, ui.px(18))
            if left > 0:
                col = tuple(int(c + (255 - c) * 0.5 * pulse) for c in (255, 216, 112))
                ui.panel(surf, box, (20, 24, 44), 240, col)
                ui.blit(surf, f"PLEASE READ THE GUIDE...  {math.ceil(left)}",
                        (box.centerx, box.y + ui.px(32)), "h1", col, True, "center")
                bar = pygame.Rect(box.x + ui.px(24), box.bottom - ui.px(24), box.w - ui.px(48), ui.px(8))
                pygame.draw.rect(surf, (50, 58, 90), bar, border_radius=ui.px(4))
                fill = bar.copy()
                fill.w = max(1, int(bar.w * (1 - left / self.min_read)))
                pygame.draw.rect(surf, col, fill, border_radius=ui.px(4))
            elif time.monotonic() - self.t0 < self.min_read + 3.0:     # a few seconds after it unlocks
                col = tuple(int(c + (255 - c) * 0.4 * pulse) for c in (120, 235, 150))
                ui.panel(surf, box, (20, 24, 44), 240, col)
                ui.blit(surf, "READY!  CLICK ANYWHERE TO START", (box.centerx, box.centery),
                        "h2", col, True, "center")