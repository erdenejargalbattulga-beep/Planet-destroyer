"""The window and the main loop.  The App owns screen changes
(show_title / show_levels / play), so screens never import each other.
"""
from __future__ import annotations

import time
from typing import Optional, Tuple

import pygame

from levels import FPS
from saves import SaveData
from sounds import Sounds
from ui import UI, WorldView, enable_hidpi
from screens.base import Scene
from screens.menu import (
    LevelSelectScene,
    TitleScene,
    ProfileSelectScene,
    NewPlayerScene,
    ScoreboardScene
)
from screens.play import PlayScene
from screens.sector_loading import SectorLoadingScene
from endless import EndlessRun
from screens.help import HelpOverlay


# =============================================================================
# The application
# =============================================================================

class App:
    def __init__(self, ui_scale: Optional[float] = None, fullscreen: bool = False,
                 size: Tuple[int, int] = (1360, 860)):
        auto = enable_hidpi()
        pygame.init()
        pygame.display.set_caption("Planet Breaker")
        info = pygame.display.Info()
        desk = (getattr(info, "current_w", 0) or 1920, getattr(info, "current_h", 0) or 1080)
        scale = ui_scale or auto
        self.windowed_size = (int(min(size[0] * scale, desk[0] * 0.92)),
                              int(min(size[1] * scale, desk[1] * 0.9)))
        self.fullscreen = False
        self.screen = pygame.display.set_mode(self.windowed_size, pygame.RESIZABLE)
        if fullscreen:
            self.toggle_fullscreen()
        self.base_scale = scale
        self.ui = UI(1.0)
        self.ui = UI(self._fit_scale())
        self.save = SaveData()
        self.sounds = Sounds(self.save.sound)
        self.sounds.music(0.25)
        self.world = WorldView(self)
        self.clock = pygame.time.Clock()
        self.running = True
        self.help: Optional[HelpOverlay] = None
        self.scene: Scene = TitleScene(self)

    def goto(self, scene: Scene):
        self.sounds.loop("", 0.0)               # the combo pulse belongs to one play screen
        self.sounds.stop_victory()
        self.scene = scene

    # Screens ask the App to switch screens, so they never import each other.
    '''def show_title(self):
        self.goto(TitleScene(self))

    def show_levels(self):
        self.goto(LevelSelectScene(self))

    def play(self, level_index: int):
        self.goto(PlayScene(self, level_index))'''

    def show_title(self):
        self.goto(TitleScene(self))

    def show_profiles(self):
        self.goto(ProfileSelectScene(self))

    def show_new_player(self):
        self.goto(NewPlayerScene(self))

    def show_scoreboard(self):
        self.goto(ScoreboardScene(self))

    def show_levels(self):
        self.goto(LevelSelectScene(self))

    def create_profile(self, name):
        error = self.save.create_profile(name)

        if error:
            return error

        self.play(0)
        return None

    def continue_profile(self, profile_id):
        if self.save.select_profile(profile_id):
            self.play(self.save.last_level_index)

    def play(self, level_index: int):
        self.save.last_level_index = level_index
        self.goto(PlayScene(self, level_index))

    def play_endless(self, run: Optional[EndlessRun] = None):
        """Endless mode: play the run's current sector (a new run if None).
        Shows the charting screen while a sector is still being built."""
        if run is None:
            run = EndlessRun()
        run.prepare(run.n)
        if run.current is None or run.error is not None:
            self.goto(SectorLoadingScene(self, run))
            return
        self.goto(PlayScene(self, run.current.level_index, endless=run))

    def quit(self):
        self.running = False

    def show_help(self, lock=False):
        self.help = HelpOverlay(self, lock)

    def toggle_fullscreen(self):
        try:
            if self.fullscreen:
                self.screen = pygame.display.set_mode(self.windowed_size, pygame.RESIZABLE)
            else:
                self.windowed_size = self.screen.get_size()
                self.screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
            self.fullscreen = not self.fullscreen
        except Exception:
            self.screen = pygame.display.set_mode(self.windowed_size, pygame.RESIZABLE)
            self.fullscreen = False
        self._resized()

    def _fit_scale(self) -> float:
        """The requested UI scale, reduced if the window is too small for it."""
        w, h = self.screen.get_size()
        return max(0.7, min(self.base_scale, h / 740.0, w / 1120.0))

    def _resized(self):
        self.screen = pygame.display.get_surface()
        if not hasattr(self, "ui"):
            return
        scale = self._fit_scale()
        if abs(scale - self.ui.scale) > 1e-3:
            self.ui = UI(scale)
        if hasattr(self, "scene"):
            self.scene.layout()

    def run(self, max_frames: int = 0):
        frames = 0
        resize_events = {pygame.VIDEORESIZE}
        if hasattr(pygame, "WINDOWSIZECHANGED"):
            resize_events.add(pygame.WINDOWSIZECHANGED)
        while self.running:
            dt = min(self.clock.tick(FPS) / 1000.0, 0.1)
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    self.running = False
                elif ev.type in resize_events:
                    if ev.type == pygame.VIDEORESIZE and not self.fullscreen:
                        surf = pygame.display.get_surface()
                        if surf is None or surf.get_size() != tuple(ev.size):
                            self.screen = pygame.display.set_mode(ev.size, pygame.RESIZABLE)
                    self._resized()
                elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_F11:
                    self.toggle_fullscreen()
                elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button in (4, 5):
                    continue                     # wheel: handled via MOUSEWHEEL
                elif ev.type == pygame.MOUSEBUTTONUP and ev.button in (4, 5):
                    continue
                elif self.help is not None:
                    self.help.handle(ev)
                else:
                    self.scene.handle(ev)
            try:
                self.scene.update(dt)
            except Exception as exc:          # never take the window down with us
                self._report(exc)
            try:
                self.scene.draw(self.screen)
                if self.help is not None:
                    self.help.draw(self.screen)
            except Exception as exc:
                self._report(exc)
            pygame.display.flip()
            self.sounds.music(0.12 if isinstance(self.scene, PlayScene) else 0.25)
            frames += 1
            if max_frames and frames >= max_frames:
                break
        pygame.quit()

    def _report(self, exc):
        import traceback
        now = time.monotonic()
        if now - getattr(self, "_last_report", 0.0) > 2.0:
            traceback.print_exc()
            self._last_report = now
        if isinstance(self.scene, PlayScene):
            sc = self.scene
            sc.planner = None
            sc.pred = None
            sc.state = "aim" if sc.state != "result" else sc.state
            sc._toast(f"Something went wrong ({type(exc).__name__}); the shot was reset.", 5)