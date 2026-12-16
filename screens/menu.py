"""Title screen and level select, over one shared looping video background.

Background.mp4 (project folder) is decoded by ffmpeg in a background thread.
If ffmpeg is missing the menu still shows animated stars:

    pip install imageio-ffmpeg
"""
from __future__ import annotations

import atexit
import math
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from typing import Optional

import pygame

from physics import BODIES, SATURN
from levels import LEVELS, SHOTS_PER_LEVEL, stars_for
from ui import (ACCENT, BG, Button, DIM, FAINT, GOLD, PANEL, PANEL_EDGE, TEXT, WARN,
                draw_star, draw_stars)
from screens.base import Scene


# Video background

VIDEO_NAMES = ("Background.mp4", "Background_1.mp4")


def _find_video() -> Optional[str]:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    paths = (os.path.join(root, n) for n in VIDEO_NAMES)
    return next((p for p in paths if os.path.isfile(p)), None)


def _find_ffmpeg() -> Optional[str]:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


class MenuBackground:
    """Looping video plus twinkling stars. Use get_background(), then call
    update() / draw() from any menu screen.

    Smooth playback, without stalling the game:
      * ffmpeg (its own process, so truly in parallel) decodes straight to the
        window size - no per-frame scaling on the game's thread.  A resize
        restarts it at the same moment of the video.
      * A reader thread keeps a few decoded frames queued; each one is shown
        on its own slot of a steady video clock (24 fps -> exactly every 5th
        frame at 120 Hz), not "whenever it happened to arrive".
      * Once faded in, the frame is blitted opaque (no per-frame alpha blend).
      * While no menu is on screen the clock stops, the queue fills up and the
        decoder simply waits: it costs nothing.
    """

    BUFFER = 4                       # decoded frames queued ahead
    MAX_DECODE = 1920 * 1080         # bigger windows: decode at this many pixels, then scale

    def __init__(self):
        self.video_path = _find_video()
        self.backend = "none"
        self.fps, self.duration = 24.0, 0.0
        self._queue: deque = deque()                   # (generation, frame index, bytes)
        self._lock = threading.Lock()
        self._want: Optional[tuple] = None             # (window size, decode size) asked for by draw()
        self._gen = 0                                  # bumped on every (re)start of the decoder
        self._frame: Optional[pygame.Surface] = None   # frame on screen, in the display's format
        self._frame_for: Optional[tuple] = None
        self.play_t = 0.0                              # video clock [s]; runs only while a menu does
        self.video_alpha = 0.0                         # fades in once frames arrive
        self._running = True
        self._proc: Optional[subprocess.Popen] = None
        self.t = 0.0
        self._star_sprites: dict = {}

        rng = random.Random(7)   # stars live in 0..1 coordinates, any window size works
        self.stars = [(rng.random(), rng.random(), rng.choice((1, 1, 2)),
                       rng.uniform(0.6, 2.2), rng.uniform(0, math.tau)) for _ in range(80)]

        if self.video_path:
            threading.Thread(target=self._reader, daemon=True).start()
        else:
            print("[menu video] Background.mp4 not found next to main.py")
        atexit.register(self.close)

    # ------------------------------------------------------------ decoding

    def _probe(self, exe: str):
        """Frame rate and length of the video, from ffmpeg's header dump."""
        try:
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
            out = subprocess.run([exe, "-hide_banner", "-i", self.video_path], capture_output=True,
                                 text=True, creationflags=flags, timeout=10).stderr
            m = re.search(r"([\d.]+) fps", out)
            if m:
                self.fps = float(m.group(1))
            m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", out)
            if m:
                self.duration = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
        except Exception:
            pass

    def _reader(self):
        exe = _find_ffmpeg()
        if not exe:
            print("[menu video] ffmpeg not found -> stars only. Fix: pip install imageio-ffmpeg")
            return
        self._probe(exe)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        try:
            while self._running:
                want = self._want
                if want is None:
                    time.sleep(0.05)
                    continue
                w, h = want[1]
                n = w * h * 3
                # Start where the clock is (after a resize: the same moment).
                first = int(self.play_t * self.fps)
                ss = (first / self.fps) % self.duration if self.duration > 0 else 0.0
                # Scale to cover, to even sizes (yuv needs them), then crop exactly.
                vf = (f"scale={w + w % 2}:{h + h % 2}:force_original_aspect_ratio=increase:"
                      f"force_divisible_by=2,format=rgb24,crop={w}:{h}")
                cmd = [exe, "-loglevel", "error", "-ss", f"{ss:.3f}", "-stream_loop", "-1",
                       "-i", self.video_path, "-an", "-vf", vf, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
                proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, creationflags=flags)
                self._proc = proc
                self.backend = "ffmpeg"
                with self._lock:
                    self._gen += 1
                    gen = self._gen
                    self._queue.clear()
                k = 0
                while self._running and self._want == want:
                    if len(self._queue) >= self.BUFFER:
                        time.sleep(0.003)                  # ahead of the clock: wait
                        continue
                    buf = bytearray(n)                     # a fresh buffer: no copy afterwards
                    view, filled = memoryview(buf), 0
                    while filled < n:
                        got = proc.stdout.readinto(view[filled:])
                        if not got:
                            break
                        filled += got
                    if filled < n:
                        if self._want != want or not self._running:
                            break
                        err = proc.stderr.read().decode("utf-8", "replace").strip()
                        raise RuntimeError(err.splitlines()[-1] if err else "no frames decoded")
                    with self._lock:
                        if self._gen == gen:
                            self._queue.append((gen, first + k, buf))
                    k += 1
                try:
                    proc.kill()
                except Exception:
                    pass
        except Exception as exc:
            print("[menu video] ffmpeg failed -> stars only.", exc)

    def close(self):
        self._running = False
        proc, self._proc = self._proc, None
        if proc is not None:
            try:
                proc.kill()
            except Exception:
                pass

    # ------------------------------------------------------------ playback

    def update(self, dt: float):
        self.t += dt
        if self._frame is None and not self._queue:
            return                                     # nothing decoded yet: clock waits
        self.play_t += dt
        target = int(self.play_t * self.fps)
        newest = None
        with self._lock:
            while self._queue and (self._queue[0][0] != self._gen or self._queue[0][1] <= target):
                item = self._queue.popleft()
                if item[0] == self._gen:
                    newest = item
        if newest is not None and self._want is not None:
            img = pygame.image.frombuffer(newest[2], self._want[1], "RGB")
            if self._want[0] != self._want[1]:
                img = pygame.transform.scale(img, self._want[0])   # only for huge windows
            self._frame = img.convert() if pygame.display.get_surface() is not None else img
            self._frame_for = self._want[0]
        if self._frame is not None:
            self.video_alpha = min(255.0, self.video_alpha + 255.0 * dt / 1.2)

    def _decode_size(self, size):
        w, h = size
        if w * h <= self.MAX_DECODE:
            return (w, h)
        k = math.sqrt(self.MAX_DECODE / (w * h))
        return (max(2, int(w * k)), max(2, int(h * k)))

    def _star(self, r: int, level: int) -> pygame.Surface:
        s = self._star_sprites.get((r, level))
        if s is None:
            b = level * 17                             # 0..255
            s = pygame.Surface((r * 2 + 1, r * 2 + 1))
            s.fill((0, 0, 0))
            pygame.draw.circle(s, (b, b, b), (r, r), r)
            self._star_sprites[(r, level)] = s
        return s

    def draw(self, surf: pygame.Surface):
        size = surf.get_size()
        want = (size, self._decode_size(size))
        if self._want != want:
            self._want = want                          # the reader restarts ffmpeg at this size
        if self._frame is not None and self._frame_for == size:
            if self.video_alpha < 255:
                surf.fill(BG)
                self._frame.set_alpha(int(self.video_alpha))
            else:
                self._frame.set_alpha(None)            # opaque: a plain copy, no blending
            surf.blit(self._frame, (0, 0))
        elif self._frame is not None:
            # Just resized: stretch the last frame until one at the new size arrives.
            surf.blit(pygame.transform.scale(self._frame, size), (0, 0))
        else:
            surf.fill(BG)
        # Twinkling stars, added straight onto the frame (no full-screen layer).
        blits = []
        for x, y, r, speed, ph in self.stars:
            b = 90 + 165 * (0.5 + 0.5 * math.sin(ph + self.t * speed))
            level = int(b * b / 255 / 17 + 0.5)        # alpha-blended look: brightness^2
            blits.append((self._star(r, level), (int(x * size[0]) - r, int(y * size[1]) - r)))
        surf.fblits(blits, pygame.BLEND_RGB_ADD)


_BACKGROUND: Optional[MenuBackground] = None


def get_background() -> MenuBackground:
    """One shared background, so switching menus never restarts the video."""
    global _BACKGROUND
    if _BACKGROUND is None:
        _BACKGROUND = MenuBackground()
    return _BACKGROUND

# This Is For Drawing Helpers
_SHADES: dict = {}

def _shade(size):
    """Dark gradient on the left (behind title/buttons) and the bottom; cached per size."""
    img = _SHADES.get(size)
    if img is None:
        w, h = size
        img = pygame.Surface(size, pygame.SRCALPHA)
        for i in range(w):                             # left edge, alpha 215 -> 0
            f = 1 - i / max(1, w - 1)
            img.fill((4, 6, 14, int(215 * f * f * (3 - 2 * f))), (i, 0, 1, h))
        bottom = pygame.Surface(size, pygame.SRCALPHA)
        for i in range(h):                             # bottom edge, alpha 170 -> 0
            f = 1 - i / max(1, h - 1)
            bottom.fill((4, 6, 14, int(170 * f * f * (3 - 2 * f))), (0, h - 1 - i, w, 1))
        img.blit(bottom, (0, 0))
        _SHADES.clear()
        _SHADES[size] = img
    return img


def spaced(ui, surf, s, pos, size, color, bold=False, spacing=0, anchor="topleft"):
    """Draw text letter by letter with extra spacing."""
    glyphs = [ui.text(c, size, color, bold) for c in s]
    sp = ui.px(spacing)
    r = pygame.Rect(0, 0, sum(g.get_width() for g in glyphs) + sp * (len(glyphs) - 1),
                    max(g.get_height() for g in glyphs))
    setattr(r, anchor, (int(pos[0]), int(pos[1])))
    x = r.x
    for g in glyphs:
        surf.blit(g, (x, r.y))
        x += g.get_width() + sp
    return r


_GLOW: dict = {}


def glow_text(ui, surf, s, pos, size, color, glow=ACCENT, spacing=0):
    """Spaced title text with a soft coloured halo. Returns the text size."""
    key = (s, size, color, glow, spacing, ui.scale)
    pad = ui.px(14)
    img = _GLOW.get(key)
    if img is None:
        r = spaced(ui, pygame.Surface((10, 10), pygame.SRCALPHA), s, (0, 0), size, color, True, spacing)
        img = pygame.Surface((r.w + pad * 2, r.h + pad * 2), pygame.SRCALPHA)
        halo = pygame.Surface(img.get_size(), pygame.SRCALPHA)
        spaced(ui, halo, s, (pad, pad), size, glow, True, spacing)
        small = pygame.transform.smoothscale(halo, (img.get_width() // 4, img.get_height() // 4))
        blur = pygame.transform.smoothscale(small, img.get_size())
        blur.set_alpha(150)
        img.blit(blur, (0, 0))
        spaced(ui, img, s, (pad, pad), size, color, True, spacing)
        _GLOW[key] = img
    surf.blit(img, (pos[0] - pad, pos[1] - pad))
    return img.get_width() - pad * 2, img.get_height() - pad * 2



# Menu button like the glass panel with a sliding accent bar

class MenuButton:
    def __init__(self, label: str, on_click, primary: bool = False):
        self.label, self.on_click, self.primary = label, on_click, primary
        self.rect = pygame.Rect(0, 0, 0, 0)
        self.hover = 0.0            # eased 0..1
        self.target = False         # mouse or keyboard focus
        self.pressed = False

    def handle(self, ev, app) -> bool:
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and self.rect.collidepoint(ev.pos):
            self.pressed = True
            app.sounds.play("click")
            return True
        if ev.type == pygame.MOUSEBUTTONUP and ev.button == 1 and self.pressed:
            self.pressed = False
            if self.rect.collidepoint(ev.pos):
                self.on_click()
            return True
        return False

    def update(self, dt: float):
        self.hover += ((1.0 if self.target else 0.0) - self.hover) * min(1.0, dt * 14)

    def draw(self, surf, ui):
        r, h = self.rect, self.hover
        hq = round(h * 8) / 8              # panels are cached, so use steps
        if self.primary:
            fill, edge, alpha = (22 + int(14 * hq), 104 + int(34 * hq), 160 + int(44 * hq)), (120, 210, 255), 215
        else:
            fill = (14 + int(18 * hq), 20 + int(26 * hq), 40 + int(40 * hq))
            edge = (int(50 + 46 * hq), int(60 + 136 * hq), int(98 + 157 * hq))
            alpha = 150 + int(50 * hq)
        ui.panel(surf, r, fill, alpha, edge, radius=8)
        bar_h = int(r.h * (0.35 + 0.65 * h))            # accent bar grows on hover
        pygame.draw.rect(surf, (255, 255, 255) if self.primary else ACCENT,
                         (r.x + ui.px(10), r.centery - bar_h // 2, ui.px(3), bar_h),
                         border_radius=ui.px(2))
        col = TEXT if h < 0.5 and not self.primary else (255, 255, 255)
        spaced(ui, surf, self.label, (r.x + ui.px(30) + int(ui.px(10) * h), r.centery), "h2", col,
               True, 3, anchor="midleft")
        if h > 0.05:                                    # chevron
            cx, cy = r.right - ui.px(26) + int(ui.px(6) * (1 - h)), r.centery
            k = ui.px(5)
            tint = (int(255 * h),) * 3
            pygame.draw.lines(surf, tint, False, [(cx - k, cy - k), (cx, cy), (cx - k, cy + k)],
                              max(2, ui.px(2)))

# This Is For Title Screen

class TitleScene(Scene):
    def __init__(self, app):
        super().__init__(app)
        self.bg = get_background()
        self.age = 0.0
        self.focus = 0
        self.buttons = [
            MenuButton("PLAY", lambda: app.play(0), primary=True),
            MenuButton("HOW TO PLAY", lambda: app.show_help()),
            MenuButton("QUIT", app.quit),
        ]
        self.layout()

    def layout(self):
        ui = self.app.ui
        r = self.app.screen.get_rect()
        self.left = max(ui.px(48), int(r.w * 0.07))
        bw, bh, gap = min(ui.px(320), r.w - self.left * 2), ui.px(54), ui.px(14)
        total = len(self.buttons) * bh + (len(self.buttons) - 1) * gap
        y = min(r.centery + ui.px(20), r.bottom - ui.px(100) - total)
        for b in self.buttons:
            b.rect = pygame.Rect(self.left, y, bw, bh)
            y += bh + gap

    def _activate(self, i: int):
        self.app.sounds.play("click")
        self.buttons[i].on_click()

    def handle(self, ev):
        if ev.type == pygame.MOUSEMOTION:
            for i, b in enumerate(self.buttons):
                if b.rect.collidepoint(ev.pos):
                    self.focus = i
        if any(b.handle(ev, self.app) for b in self.buttons):
            return
        if ev.type == pygame.KEYDOWN:
            if ev.key in (pygame.K_DOWN, pygame.K_s):
                self.focus = (self.focus + 1) % len(self.buttons)
            elif ev.key in (pygame.K_UP, pygame.K_w):
                self.focus = (self.focus - 1) % len(self.buttons)
            elif ev.key in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_KP_ENTER):
                self._activate(self.focus)
            elif ev.key == pygame.K_ESCAPE:
                self.app.quit()
            elif ev.key in (pygame.K_h, pygame.K_F1):
                self.app.show_help()

    def update(self, dt):
        self.age += dt
        self.bg.update(dt)
        for i, b in enumerate(self.buttons):
            b.target = i == self.focus
            b.update(dt)

    def draw(self, surf):
        ui = self.app.ui
        r = surf.get_rect()
        self.bg.draw(surf)
        surf.blit(_shade(r.size), (0, 0))              # readability on the text side

        x = self.left
        y = max(ui.px(40), int(r.h * 0.12))
        w1, h1 = glow_text(ui, surf, "PLANET", (x, y), "title", TEXT, ACCENT, spacing=10)
        w2, h2 = glow_text(ui, surf, "BREAKER", (x, y + h1 - ui.px(8)), "title", (150, 214, 255),
                           ACCENT, spacing=10)
        line_y = y + h1 + h2 - ui.px(2)

        # accent line with a light sweeping along it
        lw = max(w1, w2)
        lt = max(1, ui.px(2))
        pygame.draw.line(surf, (60, 74, 112), (x, line_y), (x + lw, line_y), lt)
        sweep = (self.age * 0.35) % 1.4 - 0.2
        for k in range(24):
            f = sweep + (k - 12) / 60.0
            if 0 <= f <= 1:
                a = 1 - abs(k - 12) / 12.0
                c = tuple(int(60 + (v - 60) * a) for v in (150, 214, 255))
                px = int(x + f * lw)
                pygame.draw.line(surf, c, (px, line_y), (px + 2, line_y), lt)

        spaced(ui, surf, "Real Orbits. Real Gravity. Destroy The Solar System",
               (x, line_y + ui.px(16)), "small", DIM, False, 3)
        for b in self.buttons:
            b.draw(surf, ui)

        stars = self.app.save.total_stars()
        fy = r.bottom - ui.px(34)
        if stars:
            draw_star(surf, (x + ui.px(10), fy), ui.px(10), True)
            ui.blit(surf, f"{stars} / {3 * len(LEVELS)}", (x + ui.px(28), fy), "body", GOLD, True,
                    "midleft")
        ui.blit(surf, "Real orbits  -  Real gravity  -  Every Shot Integrated Through Every Planet",
                (r.right - ui.px(28), fy), "tiny", FAINT, anchor="midright")

        if self.age < 0.7:                              # fade in from black
            ui.veil(surf, (0, 0, 0, int(255 * (1 - self.age / 0.7) ** 2)))

# This Is For The Level Select

class LevelSelectScene(Scene):
    def __init__(self, app):
        super().__init__(app)
        self.bg = get_background()
        self.cards = []
        self.hover = -1
        self.back = Button("BACK", lambda: app.show_title(), "ghost", hint="Esc")
        self.layout()

    def layout(self):
        ui = self.app.ui
        r = self.app.screen.get_rect()
        cols, gap, ch = 3, ui.px(18), ui.px(170)
        cw = min(ui.px(330), (r.w - ui.px(120)) // cols)
        x0 = r.centerx - (cols * cw + (cols - 1) * gap) // 2
        y0 = r.centery - (3 * ch + 2 * gap) // 2 + ui.px(30)
        self.cards = [(pygame.Rect(x0 + (i % cols) * (cw + gap), y0 + (i // cols) * (ch + gap), cw, ch), i)
                      for i in range(len(LEVELS))]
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

    def update(self, dt):
        self.bg.update(dt)

    def draw(self, surf):
        ui = self.app.ui
        self.bg.draw(surf)
        ui.veil(surf, (4, 6, 14, 168))                  # keep the cards readable over the video
        r = surf.get_rect()
        top = self.cards[0][0].y if self.cards else r.centery
        spaced(ui, surf, "CHOOSE A TARGET", (r.centerx, top - ui.px(70)), "h1", TEXT, True, 6,
               anchor="center")
        ui.blit(surf, f"{SHOTS_PER_LEVEL} shots per target. Lighter, slower shots score more.",
                (r.centerx, top - ui.px(38)), "body", DIM, anchor="center")
        for rect, i in self.cards:
            lv, tx = LEVELS[i], rect.x + ui.px(84)
            b = BODIES[lv.target]
            ui.panel(surf, rect, PANEL, 225, ACCENT if i == self.hover else PANEL_EDGE)
            pr = ui.px(14 + 5 * max(0.0, math.log10(b.radius / 1e6)))
            pc = (rect.x + ui.px(44), rect.y + ui.px(46))
            sprite = self.app.world._sprite(lv.target, int(pr * 1.2))
            if sprite is not None:
                surf.blit(sprite, sprite.get_rect(center=pc))
            else:                                       # no sprite file: the old circles
                if lv.target == SATURN:
                    pygame.draw.circle(surf, (196, 180, 140), pc, int(pr * 1.8), max(1, int(pr * 0.25)))
                pygame.draw.circle(surf, b.color, pc, pr)
            ui.blit(surf, f"{i + 1}  {b.name.upper()}", (tx, rect.y + ui.px(20)), "h2", TEXT, True)
            extra = 0
            if i == 0:                                  # first level: the tutorial
                ui.blit(surf, "TUTORIAL LEVEL", (tx, rect.y + ui.px(46)), "small", WARN, True)
                extra = ui.px(18)
            for k, line in enumerate(ui.wrap(lv.blurb, "small", rect.w - ui.px(100))[:4]):
                ui.blit(surf, line, (tx, rect.y + ui.px(48) + extra + k * ui.px(17)), "small", DIM)
            best = self.app.save.best.get(b.name, 0)
            draw_stars(surf, ui, (rect.x + ui.px(52), rect.bottom - ui.px(24)), stars_for(lv, best), 8)
            ui.blit(surf, f"best {best:,}" if best else "not broken yet",
                    (rect.right - ui.px(16), rect.bottom - ui.px(24)), "small",
                    GOLD if best else FAINT, anchor="midright")
        self.back.draw(surf, ui)
