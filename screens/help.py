"""The help overlay (H).
"""
from __future__ import annotations


import pygame

from ui import ACCENT, FAINT, PANEL, TEXT


HELP_TEXT = [
    ("GOAL", [
        "Destroy the target, or knock it out of its orbit, with your five shots.",
        "The red circle around the target is its HITBOX - big on purpose.",
        "  Bullseye (inner circle) or a real impact: full damage; shatters it if",
        "  the impact energy beats its integrity.",
        "  Anywhere else in the hitbox: partial damage, more near the centre.",
        "If your shot's gravity bends the target's orbit enough, that wins too.",
    ]),
    ("AIMING", [
        "Dashed arrows show where the target is going. Dots on its path and on",
        "  your tracking line mark the same times (+30 d, +60 d...): make your",
        "  shot and the target reach the same spot at the same time.",
        "After a MISS, time rewinds to your launch moment: your old shots stay",
        "  drawn, and a dashed line shows where the target was when you passed",
        "  closest. Correct and fire again. After a HIT, the game carries on",
        "  from there with the damage - that becomes your new launch moment.",
        "Masses and speeds are in things you know: 0.7 Moons, 1.5 x ISS speed...",
        "Click a value box to type: '2', '3 mars', '0.8 x earth', '-37.1' deg.",
        "Or: Up/Down speed, PgUp/PgDn mass, Left/Right direction (Shift finer),",
        "  [ ] date, hold W to wait, E Earth / P place a launch station.",
    ]),
    ("SCORE", [
        "1000 x (what the target can take / energy of ALL your shots)^(1/3).",
    ]),
    ("VIEW", [
        "Wheel zoom, drag pan, 1 overview, 2 launch site, 3 target, F11, Esc.",
        "During a flight: hold Space to speed up, S to skip.",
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
        lh = ui.px(19)
        n_lines = sum(len(b) + 2 for _, b in HELP_TEXT)
        h = min(r.h - ui.px(40), n_lines * lh + ui.px(80))
        box = pygame.Rect(0, 0, min(r.w - ui.px(40), ui.px(640)), h)
        box.center = r.center
        ui.panel(surf, box, PANEL, 248)
        y = box.y + ui.px(22)
        ui.blit(surf, "HOW TO PLAY", (box.centerx, y), "h1", TEXT, True, "midtop")
        y += ui.px(44)
        for title, lines in HELP_TEXT:
            ui.blit(surf, title, (box.x + ui.px(30), y), "small", ACCENT, True)
            y += lh
            for line in lines:
                ui.blit(surf, line, (box.x + ui.px(30), y), "small", TEXT)
                y += lh
            y += ui.px(8)
        ui.blit(surf, "press any key", (box.centerx, box.bottom - ui.px(14)), "tiny", FAINT, anchor="midbottom")