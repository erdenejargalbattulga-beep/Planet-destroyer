"""The help overlay (H).
"""
from __future__ import annotations


import pygame

from ui import ACCENT, FAINT, GOLD, PANEL, TEXT, WARN


# A line that starts with "!" is shown in bold gold, with "?" in bold orange.
STYLES = {"!": GOLD, "?": WARN}

HELP_TEXT = [
    ("GOAL", [
        "!Destroy the target with your five shots.",
        "The red circle around the target is its HITBOX - big on purpose.",
        "The closer your shot gets to the planet's center, the more damage.",
    ]),
    ("HOW TO SHOOT", [
        "!1. Click on the map to aim.",
        "!2. Set the mass and speed of your shot.",
        "!3. Press FIRE.",
        "?Hit but no damage? Make your shot much heavier.",
    ]),
    ("AIMING", [
        "Dashed arrows show where the target is going.",
        "Make your shot and the target reach the same spot at the same time.",
        "!After a MISS, time rewinds to your launch moment.",
        "Your old shots stay drawn. Correct your aim and fire again.",
    ]),
    ("SCORE", [
        "Lighter and slower shots score more points.",
    ]),
    ("CONTROLS", [
        "Mouse wheel: zoom. Drag with the mouse: move the map.",
        "Keys 1, 2, 3: whole system, your launch site, the target.",
        "In flight: hold Space to speed up, press S to skip.",
        "Esc: pause menu. F11: fullscreen.",
    ]),
]


class HelpOverlay:
    def __init__(self, app):
        self.app = app

    def handle(self, ev) -> bool:
        if ev.type == pygame.KEYDOWN or (ev.type == pygame.MOUSEBUTTONUP and ev.button == 1):
            self.app.help = None
            return True
        return ev.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEWHEEL)

    def draw(self, surf):
        ui = self.app.ui
        r = surf.get_rect()
        ui.veil(surf, (4, 6, 14, 200))
        width = min(r.w - ui.px(40), ui.px(920))
        text_w = width - ui.px(70)
        # Use the biggest text that fits in the window.
        for size, lh_px in (("h2", 30), ("body", 25), ("small", 21)):
            lh = ui.px(lh_px)
            blocks = []
            for title, lines in HELP_TEXT:
                rows = []
                for line in lines:
                    mark = line[0] if line[:1] in STYLES else ""
                    text = line[1:].strip() if mark else line
                    for part in ui.wrap(text, size, text_w):
                        rows.append((part, STYLES.get(mark)))
                blocks.append((title, rows))
            n_rows = sum(len(rows) + 1 for _, rows in blocks)
            h = n_rows * lh + len(blocks) * ui.px(16) + ui.px(110)
            if h <= r.h - ui.px(40):
                break
        h = min(h, r.h - ui.px(40))
        box = pygame.Rect(0, 0, width, h)
        box.center = r.center
        ui.panel(surf, box, PANEL, 248)
        y = box.y + ui.px(22)
        ui.blit(surf, "HOW TO PLAY", (box.centerx, y), "h1", TEXT, True, "midtop")
        y += ui.px(54)
        for title, rows in blocks:
            ui.blit(surf, title, (box.x + ui.px(36), y), size, ACCENT, True)
            y += lh
            for text, color in rows:
                if color is not None:
                    ui.blit(surf, text, (box.x + ui.px(36), y), size, color, True)
                else:
                    ui.blit(surf, text, (box.x + ui.px(36), y), size, TEXT)
                y += lh
            y += ui.px(16)
        ui.blit(surf, "press any key", (box.centerx, box.bottom - ui.px(14)), "tiny", FAINT,
                anchor="midbottom")