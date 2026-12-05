"""The help overlay: shows the How to Play picture."""
from __future__ import annotations

import os

import pygame

IMG_PATH = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "assets", "how_to_play.png"))


class HelpOverlay:
    def __init__(self, app):
        self.app = app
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
        if ev.type == pygame.KEYDOWN and ev.key in (
                pygame.K_ESCAPE, pygame.K_h, pygame.K_RETURN, pygame.K_SPACE):
            self.close()
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            self.close()

    def draw(self, surf):
        w, h = surf.get_size()
        shade = pygame.Surface((w, h))
        shade.fill((5, 7, 16))
        surf.blit(shade, (0, 0))

        if self.image is None:
            self.app.ui.blit(surf, "Help picture not found: assets/how_to_play.png",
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

    # ... the rest (handle and draw) stays exactly as before