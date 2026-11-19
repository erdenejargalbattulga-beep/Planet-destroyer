"""The title screen and the level select screen.
"""
from __future__ import annotations

import math
from typing import List, Tuple

import pygame

from physics import AU, BODIES, DAY, EPOCH_T, Ephemeris, GAME_EPOCH, SATURN
from levels import LEVELS, SHOTS_PER_LEVEL, stars_for
from ui import (
    ACCENT,
    Button,
    Camera,
    DIM,
    FAINT,
    GOLD,
    WARN,
    PANEL,
    PANEL_EDGE,
    TEXT,
    draw_star,
    draw_stars,
)
from screens.base import Scene


class TitleScene(Scene):
    """Title screen over a live, slowly turning solar system."""

    def __init__(self, app):
        super().__init__(app)
        self.eph = Ephemeris()
        self.t = EPOCH_T
        self.cam = Camera(app.screen.get_rect())
        self.buttons = [
            Button("PLAY", lambda: app.show_levels(), "primary", size="h2"),
            Button("HOW TO PLAY", lambda: app.show_help(), "normal", size="h2"),
            Button("QUIT", app.quit, "ghost", size="h2"),
        ]
        self.layout()

    def layout(self):
        ui = self.app.ui
        r = self.app.screen.get_rect()
        self.cam.rect = r
        self.cam.frame([[-6 * AU, -6 * AU], [6 * AU, 6 * AU]], margin=0.02, snap=True)
        bw, bh = ui.px(260), ui.px(50)
        y = r.centery + ui.px(30)
        for b in self.buttons:
            b.rect = pygame.Rect(r.centerx - bw // 2, y, bw, bh)
            y += bh + ui.px(14)

    def handle(self, ev):
        for b in self.buttons:
            if b.handle(ev, self.app):
                return
        if ev.type == pygame.KEYDOWN:
            if ev.key in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_KP_ENTER):
                self.app.show_levels()
            elif ev.key == pygame.K_ESCAPE:
                self.app.quit()
            elif ev.key in (pygame.K_h, pygame.K_F1):
                self.app.show_help()

    def update(self, dt):
        self.t += 25 * DAY * dt

    def draw(self, surf):
        ui = self.app.ui
        self.app.world.draw(surf, self.cam, self.eph, self.t, labels=False)
        r = surf.get_rect()
        ui.veil(surf, (5, 7, 16, 120))
        ui.blit(surf, "PLANET BREAKER", (r.centerx, r.centery - ui.px(120)), "title", TEXT, True, "center")
        ui.blit(surf, "Real orbits. Real gravity. Break the solar system.",
                (r.centerx, r.centery - ui.px(62)), "h2", DIM, anchor="center")
        for b in self.buttons:
            b.draw(surf, ui)
        stars = self.app.save.total_stars()
        if stars:
            draw_star(surf, (r.centerx - ui.px(36), r.bottom - ui.px(70)), ui.px(11), True)
            ui.blit(surf, f"{stars} / {3 * len(LEVELS)}", (r.centerx - ui.px(18), r.bottom - ui.px(70)),
                    "h2", GOLD, True, "midleft")
        ui.blit(surf, "Planet positions: JPL orbital elements for " + GAME_EPOCH.strftime("%d %B %Y") +
                "  -  Shots integrated through the gravity of every planet",
                (r.centerx, r.bottom - ui.px(30)), "small", FAINT, anchor="center")


class LevelSelectScene(Scene):
    def __init__(self, app):
        super().__init__(app)
        self.cards: List[Tuple[pygame.Rect, int]] = []
        self.hover = -1
        self.back = Button("BACK", lambda: app.show_title(), "ghost", hint="Esc")
        self.layout()

    def layout(self):
        ui = self.app.ui
        r = self.app.screen.get_rect()
        cols = 3
        cw = min(ui.px(330), (r.w - ui.px(120)) // cols)
        ch = ui.px(170)
        gap = ui.px(18)
        total_w = cols * cw + (cols - 1) * gap
        x0 = r.centerx - total_w // 2
        y0 = r.centery - (3 * ch + 2 * gap) // 2 + ui.px(30)
        self.cards = []
        for i in range(len(LEVELS)):
            cx, cy = i % cols, i // cols
            self.cards.append((pygame.Rect(x0 + cx * (cw + gap), y0 + cy * (ch + gap), cw, ch), i))
        self.back.rect = pygame.Rect(ui.px(24), ui.px(24), ui.px(120), ui.px(40))

    def handle(self, ev):
        if self.back.handle(ev, self.app):
            return
        if ev.type == pygame.MOUSEMOTION:
            self.hover = next((i for rect, i in self.cards if rect.collidepoint(ev.pos)), -1)
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
            for rect, i in self.cards:
                if rect.collidepoint(ev.pos):
                    self.app.sounds.play("click")
                    self.app.play(i)
                    return
        elif ev.type == pygame.KEYDOWN:
            if ev.key == pygame.K_ESCAPE:
                self.app.show_title()
            elif pygame.K_1 <= ev.key <= pygame.K_9:
                self.app.play(ev.key - pygame.K_1)

    def draw(self, surf):
        ui = self.app.ui
        surf.blit(self.app.world._starfield(surf.get_size()), (0, 0))
        r = surf.get_rect()
        top = self.cards[0][0].y if self.cards else r.centery
        ui.blit(surf, "CHOOSE A TARGET", (r.centerx, top - ui.px(70)), "h1", TEXT, True, "center")
        ui.blit(surf, f"{SHOTS_PER_LEVEL} shots per target. Lighter, slower shots score more.",
                (r.centerx, top - ui.px(38)), "body", DIM, anchor="center")
        for rect, i in self.cards:
            lv = LEVELS[i]
            b = BODIES[lv.target]
            hov = i == self.hover
            ui.panel(surf, rect, PANEL, 235, ACCENT if hov else PANEL_EDGE)
            pr = ui.px(14 + 5 * max(0.0, math.log10(b.radius / 1e6)))
            pc = (rect.x + ui.px(44), rect.y + ui.px(46))
            if lv.target == SATURN:
                pygame.draw.circle(surf, (196, 180, 140), pc, int(pr * 1.8), max(1, int(pr * 0.25)))
            pygame.draw.circle(surf, b.color, pc, pr)
            ui.blit(surf, f"{i + 1}  {b.name.upper()}", (rect.x + ui.px(84), rect.y + ui.px(20)),
                    "h2", TEXT, True)
            

            extra = 0
            if i == 0:                      # first level: the tutorial
                ui.blit(surf, "TUTORIAL LEVEL", (rect.x + ui.px(84), rect.y + ui.px(46)),
                        "small", WARN, True)
                extra = ui.px(18)           # push the description down a little
            for k, line in enumerate(ui.wrap(lv.blurb, "small", rect.w - ui.px(100))[:4]):
                ui.blit(surf, line, (rect.x + ui.px(84), rect.y + ui.px(48) + extra + k * ui.px(17)),
                        "small", DIM)

            

            best = self.app.save.best.get(b.name, 0)
            draw_stars(surf, ui, (rect.x + ui.px(52), rect.bottom - ui.px(24)), stars_for(lv, best), 8)
            ui.blit(surf, f"best {best:,}" if best else "not broken yet",
                    (rect.right - ui.px(16), rect.bottom - ui.px(24)), "small",
                    GOLD if best else FAINT, anchor="midright")
        self.back.draw(surf, ui)