"""Look and feel, units shown to the player, widgets, the camera and
drawing the solar system.
"""
from __future__ import annotations
from back import SpaceBackground
import os
import math
import random
import re
import sys
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pygame

from physics import (
    AU,
    BODIES,
    DAY,
    EARTH,
    Ephemeris,
    JUPITER,
    MARS,
    MERCURY,      
    MOON,
    N_BODIES,
    NEPTUNE,     
    ORBIT_OF_BODY,
    PLUTO,        
    SATURN,
    SUN,
    URANUS,       
    VENUS,        
    YEAR,
    _EMB,
    t_to_date,
)


# =============================================================================
# Look and feel
# =============================================================================

BG = (5, 7, 16)
PANEL = (14, 18, 34)
PANEL_EDGE = (50, 60, 98)
TEXT = (228, 233, 246)
DIM = (146, 156, 184)
FAINT = (92, 102, 132)
ACCENT = (96, 196, 255)
GOLD = (255, 200, 90)
GOOD = (110, 232, 150)
BAD = (255, 98, 98)
WARN = (255, 172, 82)
TRAJ_A = (96, 196, 255)
TRAJ_B = (255, 120, 220)

FONT_NAMES = "segoeui,helveticaneue,helvetica,arial,dejavusans,liberationsans,freesans"
FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "fonts")
FONT_FILES = {False: "Inter-Regular.otf", True: "Inter-Bold.otf"}


def enable_hidpi() -> float:
    """Declare DPI awareness on Windows (crisp text at 125%/150% scaling);
    returns the display scale factor."""
    if sys.platform != "win32":
        return 1.0
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
        try:
            dpi = ctypes.windll.user32.GetDpiForSystem()
        except Exception:
            hdc = ctypes.windll.user32.GetDC(0)
            dpi = ctypes.windll.gdi32.GetDeviceCaps(hdc, 88)
            ctypes.windll.user32.ReleaseDC(0, hdc)
        return max(1.0, dpi / 96.0)
    except Exception:
        return 1.0


class UI:
    """Fonts, sizes and cached text rendering."""

    SIZES = {"tiny": 11, "small": 13, "body": 15, "h2": 18, "h1": 26, "big": 40, "title": 68}

    def __init__(self, scale: float):
        self.scale = scale
        self.fonts = {}
        self.cache: Dict[tuple, "pygame.Surface"] = {}
        self.panel_cache: Dict[tuple, "pygame.Surface"] = {}

    def px(self, v: float) -> int:
        return max(1, int(round(v * self.scale)))

    def font(self, size: str, bold: bool = False):
        key = (size, bold)
        f = self.fonts.get(key)
        if f is None:
            pts = self.px(self.SIZES[size])
            path = os.path.join(FONT_DIR, FONT_FILES[bool(bold)])
            try:
                f = pygame.font.Font(path, pts)              # the bundled Inter font
            except Exception:
                try:
                    f = pygame.font.SysFont(FONT_NAMES, pts, bold=bold)   # old behaviour
                except Exception:
                    f = pygame.font.Font(None, int(pts * 1.3))
            self.fonts[key] = f
        return f
 

    def text(self, s: str, size: str = "body", color=TEXT, bold: bool = False):
        key = (s, size, color, bold)
        surf = self.cache.get(key)
        if surf is None:
            if len(self.cache) > 1500:
                self.cache.clear()
            surf = self.font(size, bold).render(s, True, color)
            self.cache[key] = surf
        return surf

    def blit(self, surf, s: str, pos, size="body", color=TEXT, bold=False, anchor="topleft"):
        img = self.text(s, size, color, bold)
        r = img.get_rect()
        setattr(r, anchor, (int(pos[0]), int(pos[1])))
        surf.blit(img, r)
        return r

    def blit_fit(self, surf, s: str, pos, width: int, size="body", color=TEXT, bold=False,
                 anchor="topleft"):
        """Like blit, but never wider than `width`: steps down to smaller
        type, then trims the end with an ellipsis."""
        order = ["h2", "body", "small", "tiny"]
        sizes = order[order.index(size):] if size in order else [size]
        for sz in sizes:
            if self.font(sz, bold).size(s)[0] <= width:
                return self.blit(surf, s, pos, sz, color, bold, anchor)
        sz = sizes[-1]
        t = s
        while len(t) > 1 and self.font(sz, bold).size(t + "...")[0] > width:
            t = t[:-1]
        return self.blit(surf, t.rstrip() + "...", pos, sz, color, bold, anchor)

    def wrap(self, s: str, size: str, width: int) -> List[str]:
        font = self.font(size)
        words, lines, cur = s.split(), [], ""
        for w in words:
            trial = (cur + " " + w).strip()
            if font.size(trial)[0] <= width or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return lines

    def veil(self, surf, rgba):
        """Full-screen translucent overlay (cached per size and colour)."""
        rgba = tuple(int(c) for c in rgba[:3]) + (int(rgba[3]) // 8 * 8,)
        key = ("veil", surf.get_size(), rgba)
        img = self.panel_cache.get(key)
        if img is None:
            if len(self.panel_cache) > 64:
                self.panel_cache.clear()
            img = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
            img.fill(rgba)
            self.panel_cache[key] = img
        surf.blit(img, (0, 0))

    def panel(self, surf, rect, color=PANEL, alpha=232, edge=PANEL_EDGE, radius=12):
        key = (rect.w, rect.h, color, alpha, edge, radius)
        img = self.panel_cache.get(key)
        if img is None:
            if len(self.panel_cache) > 64:
                self.panel_cache.clear()
            img = pygame.Surface((max(1, rect.w), max(1, rect.h)), pygame.SRCALPHA)
            r = self.px(radius)
            pygame.draw.rect(img, color + (alpha,), img.get_rect(), border_radius=r)
            if edge is not None:
                pygame.draw.rect(img, edge + (255,), img.get_rect(), 1, border_radius=r)
            self.panel_cache[key] = img
        surf.blit(img, rect.topleft)


def draw_star(surf, center, r, filled: bool, color=GOLD):
    pts = []
    for k in range(10):
        a = -math.pi / 2 + k * math.pi / 5
        rr = r if k % 2 == 0 else r * 0.45
        pts.append((center[0] + rr * math.cos(a), center[1] + rr * math.sin(a)))
    if filled:
        pygame.draw.polygon(surf, color, pts)
    else:
        pygame.draw.polygon(surf, (90, 90, 110), pts, 1)


def draw_stars(surf, ui: UI, center, n: int, size: float = 10.0, total: int = 3):
    r = ui.px(size)
    gap = r * 2.4
    x0 = center[0] - gap * (total - 1) / 2
    for k in range(total):
        draw_star(surf, (x0 + k * gap, center[1]), r, k < n)


def lerp_color(a, b, f):
    f = min(1.0, max(0.0, f))
    return tuple(int(a[i] + (b[i] - a[i]) * f) for i in range(3))


# -----------------------------------------------------------------------------
# Relatable units.  The player never sees kilograms or km/s: every mass and
# speed is shown as a multiple of something familiar.
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class RefUnit:
    key: str             # what you can type
    value: float         # SI value of one unit
    one: str             # label for 1 (e.g. "Moon")
    many: str            # label for several (e.g. "Moons")
    what: str            # explanation for the player
    aliases: Tuple[str, ...] = ()


MASS_REFS: List[RefUnit] = [
    RefUnit("pyramid", 6.0e9, "Great Pyramid", "Great Pyramids", "the Great Pyramid of Giza",
            ("pyramids",)),
    RefUnit("everest", 1.6e14, "Everest", "Everests", "Mount Everest", ("everests",)),
    RefUnit("phobos", 1.0659e16, "Phobos", "Phobos", "Phobos, Mars's little moon"),
    RefUnit("air", 5.15e18, "Earth atmosphere", "Earth atmospheres", "all the air around Earth",
            ("atmosphere", "atmospheres", "earth atmosphere", "earth atmospheres")),
    RefUnit("ocean", 1.4e21, "Earth ocean", "Earth oceans", "all the water in Earth's oceans",
            ("oceans", "earth ocean", "earth oceans", "earth's oceans")),
    RefUnit("moon", BODIES[MOON].mass, "Moon", "Moons", "our Moon", ("moons", "mmoon")),
    RefUnit("mars", BODIES[MARS].mass, "Mars", "Mars", "the planet Mars"),
    RefUnit("earth", BODIES[EARTH].mass, "Earth", "Earths", "the Earth", ("earths", "mearth", "me")),
    RefUnit("jupiter", BODIES[JUPITER].mass, "Jupiter", "Jupiters", "the planet Jupiter",
            ("jupiters", "mjup", "mj")),
    RefUnit("sun", BODIES[SUN].mass, "Sun", "Suns", "the Sun", ("suns", "msun")),
]

SPEED_REFS: List[RefUnit] = [
    RefUnit("jet", 250.0, "jet", "jet", "a passenger jet", ("jets", "plane", "airliner")),
    RefUnit("bullet", 1000.0, "bullet", "bullet", "a rifle bullet", ("bullets",)),
    RefUnit("iss", 7660.0, "ISS", "ISS", "the Space Station orbiting Earth", ("station",)),
    RefUnit("earth", 29780.0, "Earth's orbit", "Earth's orbit", "Earth's speed around the Sun",
            ("orbit",)),
    RefUnit("probe", 191700.0, "fastest probe", "fastest probe",
            "Parker Solar Probe, fastest thing ever built", ("parker", "probes")),
]

SUN_LUMINOSITY = 3.828e26        # W
DINO_IMPACT = 4.2e23             # J, the asteroid that ended the dinosaurs (~100 Tt TNT)
TSAR_BOMBA = 2.1e17              # J, the largest bomb ever detonated


SI_MASS = {"kg": 1.0, "t": 1e3, "tons": 1e3, "tonnes": 1e3}
SI_SPEED = {"km/s": 1e3, "kms": 1e3, "kmps": 1e3, "m/s": 1.0, "ms": 1.0}


def pick_unit(value: float, refs: List[RefUnit], current: Optional[str] = None) -> RefUnit:
    """The unit to show `value` in.  Normally the largest unit not more than
    2.5x the value (1.2x for speeds: "1.7 x ISS" reads better than "0.44 x
    Earth's orbit"), so numbers stay readable; a unit already in use is kept
    while the value stays within a generous window around it, so the unit
    does not flicker as a slider moves.  A unit the player typed sticks."""
    if current is not None:
        for i, u in enumerate(refs):
            if u.key == current:
                hi = refs[i + 1].value * 3 if i + 1 < len(refs) else math.inf
                if u.value / 10 <= value < hi:
                    return u
    best = refs[0]
    reach = 1.2 if refs is SPEED_REFS else 2.5
    for u in refs:
        if u.value <= reach * value:
            best = u
    return best


def fmt_ref(value: float, unit: RefUnit, digits: int = 4) -> str:
    x = value / unit.value
    if unit in SPEED_REFS:
        return f"{x:.{digits}g} x {unit.one}"
    return f"{x:.{digits}g} {unit.one if abs(x - 1) < 1e-9 else unit.many}"


def fmt_mass(kg: float, digits: int = 3, unit: Optional[str] = None) -> str:
    return fmt_ref(kg, pick_unit(kg, MASS_REFS, unit), digits)


def fmt_speed(ms: float, digits: int = 3, unit: Optional[str] = None) -> str:
    return fmt_ref(ms, pick_unit(ms, SPEED_REFS, unit), digits)


def fmt_energy(joules: float) -> str:
    """Energies as something you can picture."""
    if joules >= 0.5 * SUN_LUMINOSITY:
        return f"the Sun's output for {fmt_span(joules / SUN_LUMINOSITY, fine=True)}"
    if joules >= 0.5 * DINO_IMPACT:
        n = joules / DINO_IMPACT
        return f"{n:,.3g} dinosaur-killer impact{'s' if n >= 1.5 else ''}"
    n = joules / TSAR_BOMBA
    if n < 1:
        return f"{100 * n:.2g}% of the biggest bomb ever"
    return f"{n:,.3g} x the biggest bomb ever"


def parse_ref(text: str, refs: List[RefUnit], current: str,
              si_units: Dict[str, float]) -> Tuple[Optional[float], Optional[str]]:
    """Parse '2', '2 moons', '0.5 x earth', '3.2iss' (or SI like '12 km/s').
    A bare number is in the unit currently shown.  Returns (SI value, unit key)."""
    t = text.strip().lower().replace("\u00d7", "x").replace("*", " ")
    t = re.sub(r"\s+", " ", t)
    m = re.match(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)\s*(?:x\s*)?(.*)$", t)
    if not m:
        return None, None
    try:
        num = float(m.group(1))
    except ValueError:
        return None, None
    word = m.group(2).strip().rstrip(".")
    for prefix in ("the ", "a "):
        if word.startswith(prefix):
            word = word[len(prefix):]
    word = word.replace("'s", "").replace(" speed", "").replace(" orbit", "").strip()
    if word == "":
        unit = next(u for u in refs if u.key == current)
        return num * unit.value, unit.key
    for u in refs:
        names = {u.key, u.one.lower(), u.many.lower()} | set(u.aliases)
        if word in names or word.replace(" ", "") in names:
            return num * u.value, u.key
    compact = word.replace(" ", "")
    if compact in si_units:
        return num * si_units[compact], current
    return None, None


def fmt_dist(m: float) -> str:
    if not math.isfinite(m):
        return "-"
    if m >= 0.01 * AU:
        return f"{m / AU:,.3f} AU"
    return f"{m / 1000:,.0f} km"


def fmt_span(s: float, fine: bool = False) -> str:
    s = abs(s)
    if fine and s < 120:
        return f"{s:.3g} seconds"
    if s < 2 * 3600:
        return f"{s / 60:.0f} min"
    if s < 2 * DAY:
        return f"{s / 3600:.1f} h"
    if s < 2 * YEAR:
        return f"{s / DAY:.0f} days"
    return f"{s / YEAR:.1f} years"


def fmt_date(t: float) -> str:
    try:
        return t_to_date(t).strftime("%Y-%m-%d")
    except (OverflowError, ValueError):
        return "far future"


# =============================================================================
# Widgets
# =============================================================================

class Button:
    STYLES = {
        "normal": ((30, 37, 64), (44, 54, 92), TEXT),
        "primary": ((22, 104, 160), (34, 136, 204), (255, 255, 255)),
        "fire": ((178, 52, 52), (222, 72, 64), (255, 255, 255)),
        "ghost": ((18, 22, 40), (34, 42, 72), DIM),
    }

    def __init__(self, label: str, on_click: Callable[[], None], style: str = "normal",
                 hint: str = "", size: str = "body", hold: bool = False):
        self.label, self.on_click, self.style, self.hint, self.size = label, on_click, style, hint, size
        self.rect = pygame.Rect(0, 0, 0, 0)
        self.enabled = True
        self.visible = True
        self.hover = False
        self.pressed = False
        self.hold = hold          # active while held (no click)

    def handle(self, ev, app) -> bool:
        if not (self.visible and self.enabled):
            self.pressed = False
            return False
        if ev.type == pygame.MOUSEMOTION:
            self.hover = self.rect.collidepoint(ev.pos)
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and self.rect.collidepoint(ev.pos):
            self.pressed = True
            if not self.hold:
                app.sounds.play("click")
            return True
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1 and self.pressed:
            self.pressed = False
            if not self.hold and self.rect.collidepoint(ev.pos):
                self.on_click()
            return True
        return False

    def draw(self, surf, ui: UI):
        if not self.visible or self.rect.w <= 0:
            return
        base, hover, fg = self.STYLES[self.style]
        if not self.enabled:
            base, hover, fg = (24, 28, 44), (24, 28, 44), FAINT
        col = hover if (self.hover or self.pressed) else base
        pygame.draw.rect(surf, col, self.rect, border_radius=ui.px(7))
        if self.style == "normal" and self.enabled:
            pygame.draw.rect(surf, (60, 72, 116), self.rect, 1, border_radius=ui.px(7))
        bold = self.style in ("primary", "fire")
        if self.hint:
            img = ui.text(self.label, self.size, fg, bold)
            hint = ui.text(self.hint, "tiny", lerp_color(fg, col, 0.35))
            total = img.get_width() + ui.px(8) + hint.get_width()
            x = self.rect.centerx - total // 2
            surf.blit(img, img.get_rect(midleft=(x, self.rect.centery)))
            surf.blit(hint, hint.get_rect(midleft=(x + img.get_width() + ui.px(8), self.rect.centery + 1)))
        else:
            img = ui.text(self.label, self.size, fg, bold)
            surf.blit(img, img.get_rect(center=self.rect.center))


class Slider:
    """A horizontal slider over [lo, hi], logarithmic by default."""

    def __init__(self, lo: float, hi: float, value: float, on_change: Callable[[float], None],
                 log: bool = True):
        self.lo, self.hi, self.log = lo, hi, log
        self.value = value
        self.on_change = on_change
        self.rect = pygame.Rect(0, 0, 0, 0)
        self.dragging = False
        self.hover = False

    def _frac(self, v):
        if self.log:
            return (math.log(v) - math.log(self.lo)) / (math.log(self.hi) - math.log(self.lo))
        return (v - self.lo) / (self.hi - self.lo)

    def _value(self, f):
        f = min(1.0, max(0.0, f))
        if self.log:
            return math.exp(math.log(self.lo) + f * (math.log(self.hi) - math.log(self.lo)))
        return self.lo + f * (self.hi - self.lo)

    def _set_from_x(self, x):
        f = (x - self.rect.x) / max(1, self.rect.w)
        self.on_change(self._value(f))

    def handle(self, ev, app) -> bool:
        hit = self.rect.inflate(app.ui.px(8), app.ui.px(14))
        if ev.type == pygame.MOUSEMOTION:
            self.hover = hit.collidepoint(ev.pos)
            if self.dragging:
                self._set_from_x(ev.pos[0])
                return True
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and hit.collidepoint(ev.pos):
            self.dragging = True
            self._set_from_x(ev.pos[0])
            return True
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1 and self.dragging:
            self.dragging = False
            return True
        elif ev.type == pygame.MOUSEWHEEL and self.hover:
            fine = pygame.key.get_mods() & pygame.KMOD_SHIFT
            step = 0.002 if fine else 0.02
            self.on_change(self._value(self._frac(self.value) + step * ev.y))
            return True
        return False

    def draw(self, surf, ui: UI, color=ACCENT):
        r = self.rect
        cy = r.centery
        pygame.draw.line(surf, (44, 52, 86), (r.x, cy), (r.right, cy), ui.px(4))
        f = min(1.0, max(0.0, self._frac(self.value)))
        x = r.x + f * r.w
        pygame.draw.line(surf, color, (r.x, cy), (int(x), cy), ui.px(4))
        rad = ui.px(8 if (self.hover or self.dragging) else 7)
        pygame.draw.circle(surf, (240, 244, 255), (int(x), cy), rad)
        pygame.draw.circle(surf, color, (int(x), cy), rad, ui.px(2))


class Dial:
    """Aim dial: shows (and sets, by dragging) the launch direction as it
    appears on the map, with prograde / sunward markers."""

    def __init__(self, on_change: Callable[[float], None]):
        self.on_change = on_change          # receives a WORLD angle
        self.rect = pygame.Rect(0, 0, 0, 0)
        self.dragging = False

    def _angle_at(self, pos):
        dx = pos[0] - self.rect.centerx
        dy = pos[1] - self.rect.centery
        return math.atan2(-dy, dx)

    def handle(self, ev, app) -> bool:
        inside = self.rect.collidepoint(ev.pos) if hasattr(ev, "pos") else False
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and inside:
            self.dragging = True
            self.on_change(self._angle_at(ev.pos))
            return True
        if ev.type == pygame.MOUSEMOTION and self.dragging:
            self.on_change(self._angle_at(ev.pos))
            return True
        if ev.type == pygame.MOUSEBUTTONUP and ev.button == 1 and self.dragging:
            self.dragging = False
            return True
        return False

    def draw(self, surf, ui: UI, world_angle: float, prograde: float, sun_angle: float):
        c = self.rect.center
        R = self.rect.w // 2
        pygame.draw.circle(surf, (20, 26, 48), c, R)
        pygame.draw.circle(surf, (58, 70, 112), c, R, 1)
        for k in range(36):
            a = k * math.pi / 18
            r0 = R - (ui.px(7) if k % 9 == 0 else ui.px(3))
            pygame.draw.line(surf, (70, 82, 124), (c[0] + r0 * math.cos(a), c[1] - r0 * math.sin(a)),
                             (c[0] + (R - 1) * math.cos(a), c[1] - (R - 1) * math.sin(a)), 1)

        def mark(a, color, label):
            p = (c[0] + (R - ui.px(14)) * math.cos(a), c[1] - (R - ui.px(14)) * math.sin(a))
            pygame.draw.circle(surf, color, (int(p[0]), int(p[1])), ui.px(3))
            img = ui.text(label, "tiny", color)
            q = (c[0] + (R + ui.px(11)) * math.cos(a), c[1] - (R + ui.px(11)) * math.sin(a))
            surf.blit(img, img.get_rect(center=(int(q[0]), int(q[1]))))
        mark(prograde, GOOD, "prograde")
        mark(sun_angle, GOLD, "Sun")
        tip = (c[0] + (R - ui.px(4)) * math.cos(world_angle), c[1] - (R - ui.px(4)) * math.sin(world_angle))
        pygame.draw.line(surf, ACCENT, c, tip, ui.px(3))
        pygame.draw.circle(surf, ACCENT, (int(tip[0]), int(tip[1])), ui.px(4))
        pygame.draw.circle(surf, (230, 236, 250), c, ui.px(4))


_QTY = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)([a-z/]*)$")
SPEED_UNITS = {"": 1e3, "km/s": 1e3, "kms": 1e3, "km": 1e3, "m/s": 1.0, "ms": 1.0}
MASS_UNITS = {"": 1.0, "kg": 1.0, "t": 1e3,
              "mmoon": BODIES[MOON].mass, "moon": BODIES[MOON].mass,
              "mearth": BODIES[EARTH].mass, "me": BODIES[EARTH].mass, "earth": BODIES[EARTH].mass,
              "mjup": BODIES[JUPITER].mass, "mj": BODIES[JUPITER].mass, "jupiter": BODIES[JUPITER].mass,
              "msun": BODIES[SUN].mass, "sun": BODIES[SUN].mass}


def parse_quantity(text: str, units: Dict[str, float], default: str = "") -> Optional[float]:
    """Parse '12.5', '12.5 km/s', '5e22', '0.3 Mearth' ... into SI units (None if invalid)."""
    t = text.strip().lower().replace(" ", "")
    if t.endswith(default.lower().replace(" ", "")) and default and _QTY.match(t) is None:
        t = t[: -len(default)]
    m = _QTY.match(t)
    if not m or m.group(2) not in units:
        return None
    v = float(m.group(1)) * units[m.group(2)]
    return v if math.isfinite(v) else None


class TextField:
    """A box showing a value; click it to type an exact one.

    While editing it takes every key (so typing never triggers shortcuts):
    Enter accepts, Esc cancels, Tab accepts and moves on.  The first key
    typed replaces the whole value.
    """

    ALLOWED = set("0123456789.+-/ abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")

    def __init__(self, display: Callable[[], str], commit: Callable[[str], Optional[str]]):
        self.display, self.commit = display, commit
        self.rect = pygame.Rect(0, 0, 0, 0)
        self.editing = False
        self.buffer = ""
        self.fresh = False

    def begin(self):
        self.editing = True
        self.buffer = self.display()
        self.fresh = True

    def cancel(self):
        self.editing = False

    def finish(self) -> Optional[str]:
        self.editing = False
        text = self.buffer.strip()
        return self.commit(text) if text else None

    def key(self, ev) -> Optional[str]:
        k = ev.key
        if k in (pygame.K_RETURN, pygame.K_KP_ENTER):
            return "done"
        if k == pygame.K_ESCAPE:
            return "cancel"
        if k == pygame.K_TAB:
            return "next"
        if k == pygame.K_BACKSPACE:
            self.buffer = "" if self.fresh else self.buffer[:-1]
            self.fresh = False
            return None
        ch = getattr(ev, "unicode", "") or ""
        if len(ch) == 1 and ch in self.ALLOWED:
            self.buffer = ch if self.fresh else (self.buffer + ch)[:28]
            self.fresh = False
        return None

    def draw(self, surf, ui: UI):
        r = self.rect
        pygame.draw.rect(surf, (32, 40, 72) if self.editing else (20, 26, 48), r, border_radius=ui.px(5))
        pygame.draw.rect(surf, ACCENT if self.editing else (58, 70, 112), r, 1, border_radius=ui.px(5))
        text = self.buffer if self.editing else self.display()
        pad = ui.px(7)
        bold = not self.editing
        size = "body"
        for size in ("body", "small", "tiny"):          # shrink to fit rather than cut off
            if ui.font(size, bold).size(text)[0] <= r.w - 2 * pad:
                break
        img = ui.text(text, size, TEXT if self.editing else ACCENT, bold=bold)
        tr = img.get_rect(midright=(r.right - pad, r.centery))
        if self.editing and self.fresh:
            pygame.draw.rect(surf, (40, 90, 140), tr.inflate(ui.px(4), 0))
        if tr.x < r.x + pad:                      # long text: show its right end
            area = pygame.Rect(tr.w - (r.w - 2 * pad), 0, r.w - 2 * pad, tr.h)
            surf.blit(img, (r.x + pad, tr.y), area)
        else:
            surf.blit(img, tr)
        if self.editing and int(time.monotonic() * 2) % 2 == 0:
            x = min(r.right - pad + 1, tr.right + 1)
            pygame.draw.line(surf, TEXT, (x, r.y + ui.px(5)), (x, r.bottom - ui.px(5)), 1)


class KeyRepeat:
    """Our own key-repeat for adjustment keys (so FIRE never auto-repeats)."""

    def __init__(self, delay=0.32, interval=0.035):
        self.delay, self.interval = delay, interval
        self.held: Dict[int, float] = {}

    def update(self, dt, keys, watched) -> List[int]:
        fired = []
        for k in watched:
            if keys[k]:
                t = self.held.get(k)
                if t is None:
                    self.held[k] = 0.0
                    fired.append(k)
                else:
                    t += dt
                    if t >= self.delay:
                        n = int((t - self.delay) / self.interval) - int((t - dt - self.delay) / self.interval) \
                            if t - dt >= self.delay else 1
                        fired += [k] * max(0, min(n, 4))
                    self.held[k] = t
            else:
                self.held.pop(k, None)
        return fired


# =============================================================================
# Camera and drawing the solar system
# =============================================================================

class Camera:
    """World (m, y up) <-> screen (px, y down) inside a viewport rect, with
    smooth animated moves."""

    MIN_SCALE, MAX_SCALE = 1e-14, 1e-3

    def __init__(self, rect):
        self.rect = pygame.Rect(rect)
        self.center = np.zeros(2)
        self.scale = 1e-9
        self.goal_center = self.center.copy()
        self.goal_scale = self.scale
        self.shake = 0.0
        self._offset = (0.0, 0.0)
        self._shake_t = 0.0
        self._shake_phase = [random.uniform(0, 2 * math.pi) for _ in range(4)]
        self._punch = 0.0                 # zoom punch: strength, and how long ago it started
        self._punch_age = 1e9
        self._punch_f = 1.0               # punch zoom factor currently applied to scale

    def to_screen(self, pts) -> np.ndarray:
        pts = np.asarray(pts, dtype=float)
        cx = self.rect.centerx + self._offset[0]
        cy = self.rect.centery + self._offset[1]
        x = cx + (pts[..., 0] - self.center[0]) * self.scale
        y = cy - (pts[..., 1] - self.center[1]) * self.scale
        return np.stack([x, y], axis=-1)

    def to_world(self, sx, sy) -> np.ndarray:
        return np.array([self.center[0] + (sx - self.rect.centerx) / self.scale,
                         self.center[1] - (sy - self.rect.centery) / self.scale])

    def frame(self, points, margin: float = 0.14, min_half: float = 1e6, snap: bool = False):
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        half = np.maximum((hi - lo) / 2, min_half)
        sx = self.rect.w * (1 - 2 * margin) / (2 * half[0])
        sy = self.rect.h * (1 - 2 * margin) / (2 * half[1])
        self.goal_center = (lo + hi) / 2
        self.goal_scale = float(np.clip(min(sx, sy), self.MIN_SCALE, self.MAX_SCALE))
        if snap:
            self.center = self.goal_center.copy()
            self.scale = self.goal_scale

    def punch(self, amount: float):
        """A quick zoom-in that eases back out (amount 0.1 = 10% closer)."""
        self._punch = max(amount, 0.0)
        self._punch_age = 0.0

    def update(self, dt: float, rate: float = 5.0):
        k = 1.0 - math.exp(-rate * dt)
        # Zoom in log space; move the centre so the goal point glides toward the
        # middle of the screen at the same pace *in pixels*.  (Moving the centre
        # in metres while zooming fast in log space flings the target off-screen
        # half-way through a zoom-in.)
        new_scale = math.exp(math.log(self.scale) + (math.log(self.goal_scale) - math.log(self.scale)) * k)
        self.center = self.goal_center - (self.goal_center - self.center) * (self.scale * (1 - k) / new_scale)
        self.scale = new_scale
        self._update_punch(dt)
        self.update_shake(dt)

    def _update_punch(self, dt: float):
        if self._punch_age > 3.0 and self._punch_f == 1.0:
            return
        self._punch_age += dt
        t = self._punch_age
        # Fast attack (~60 ms), slow release (~0.45 s): smooth both ways.
        f = 1.0 + self._punch * (1 - math.exp(-t / 0.06)) * math.exp(-t / 0.45)
        if t > 3.0:
            f = 1.0
        self.scale = float(np.clip(self.scale * f / self._punch_f, self.MIN_SCALE, self.MAX_SCALE))
        self._punch_f = f

    def update_shake(self, dt: float):
        """Smooth shake: a few incommensurate sine waves rather than a new
        random jump every frame (which looks like static at high frame rates)."""
        self._shake_t += dt
        if self.shake > 0.05:
            a, t, ph = self.shake, self._shake_t, self._shake_phase
            x = 0.65 * math.sin(t * 37.0 + ph[0]) + 0.35 * math.sin(t * 61.0 + ph[1])
            y = 0.65 * math.sin(t * 41.0 + ph[2]) + 0.35 * math.sin(t * 67.0 + ph[3])
            self._offset = (a * x, a * y)
            self.shake *= math.exp(-6.0 * dt)
        else:
            self._offset = (0.0, 0.0)

    def zoom_at(self, factor: float, sx: float, sy: float):
        w = self.to_world(sx, sy)
        self.scale = float(np.clip(self.scale * factor, self.MIN_SCALE, self.MAX_SCALE))
        self.center = np.array([w[0] - (sx - self.rect.centerx) / self.scale,
                                w[1] + (sy - self.rect.centery) / self.scale])
        self.goal_center, self.goal_scale = self.center.copy(), self.scale

    def pan(self, dx: float, dy: float):
        self.center = self.center + np.array([-dx / self.scale, dy / self.scale])
        self.goal_center, self.goal_scale = self.center.copy(), self.scale


def clip_segments(pts: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> List[np.ndarray]:
    """Clip a polyline to a rectangle (Liang-Barsky on every segment at once).

    Returns the visible runs.  Segments that cross the rectangle are cut at
    its edges rather than dropped, so a line between two far off-screen
    points still shows where it passes through the view."""
    p, q = pts[:-1], pts[1:]
    d = q - p
    t0 = np.zeros(len(d))
    t1 = np.ones(len(d))
    ok = np.isfinite(d).all(axis=1) & np.isfinite(p).all(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        for dd, pp, lo, hi in ((d[:, 0], p[:, 0], x0, x1), (d[:, 1], p[:, 1], y0, y1)):
            zero = np.abs(dd) < 1e-12
            ok &= ~zero | ((pp >= lo) & (pp <= hi))
            ta = (lo - pp) / dd
            tb = (hi - pp) / dd
            tmin = np.where(zero, -np.inf, np.minimum(ta, tb))
            tmax = np.where(zero, np.inf, np.maximum(ta, tb))
            t0 = np.maximum(t0, tmin)
            t1 = np.minimum(t1, tmax)
    ok &= t0 <= t1
    idx = np.flatnonzero(ok)
    if idx.size == 0:
        return []
    a = p[idx] + t0[idx, None] * d[idx]
    b = p[idx] + t1[idx, None] * d[idx]
    runs: List[np.ndarray] = []
    cur = [a[0], b[0]]
    for k in range(1, len(idx)):
        joined = idx[k] == idx[k - 1] + 1 and t1[idx[k - 1]] >= 1.0 and t0[idx[k]] <= 0.0
        if joined:
            cur.append(b[k])
        else:
            runs.append(np.array(cur))
            cur = [a[k], b[k]]
    runs.append(np.array(cur))
    return runs


def draw_polyline(surf, pts, color, width: int = 1, clip=None):
    """Draw a polyline of screen points, clipped to the surface (so huge
    off-screen coordinates never reach pygame, and nothing visible is lost)."""
    if len(pts) < 2:
        return
    w, h = surf.get_size()
    m = 8
    pts = np.asarray(pts, dtype=float)
    lo, hi = pts.min(axis=0), pts.max(axis=0)          # NaN-aware fast paths
    if np.isfinite(lo).all():
        if hi[0] < -m or lo[0] > w + m or hi[1] < -m or lo[1] > h + m:
            return                                      # entirely off screen
        if lo[0] >= -m and hi[0] <= w + m and lo[1] >= -m and hi[1] <= h + m:
            if width <= 1:                              # entirely on screen
                pygame.draw.aalines(surf, color, False, pts.tolist())
            else:
                pygame.draw.lines(surf, color, False, pts.tolist(), width)
            return
    for run in clip_segments(pts, -m, -m, w + m, h + m):
        if len(run) < 2:
            continue
        if width <= 1:
            pygame.draw.aalines(surf, color, False, run.tolist())
        else:
            pygame.draw.lines(surf, color, False, run.tolist(), width)


def orbit_screen_points(eph: "Ephemeris", body: int, t: float, cam: "Camera", origin) -> Optional[np.ndarray]:
    """Screen points of a body's orbit, accurate at any zoom.

    Starting from a coarse ellipse, the on-screen stretches are repeatedly
    subdivided in eccentric anomaly (off-screen stretches are dropped) until
    every visible segment is at most a few pixels long.  The curve uses the
    elements of time t, so it runs exactly through the body.  Separate
    pieces are split by NaN rows (draw_polyline breaks the line there)."""
    r = cam.rect
    x0, x1, y0, y1 = r.x - 20, r.right + 20, r.y - 20, r.bottom + 20
    Es = np.linspace(0.0, 2.0 * math.pi, 361)
    scr = None
    for _ in range(8):
        rel = eph.orbit_points(body, t, Es)
        if rel is None:
            return None
        scr = cam.to_screen(rel + origin)
        p, q = scr[:-1], scr[1:]
        length = np.hypot(*(q - p).T)
        pad = 0.35 * length
        with np.errstate(invalid="ignore"):
            vis = ((np.maximum(p[:, 0], q[:, 0]) + pad >= x0) & (np.minimum(p[:, 0], q[:, 0]) - pad <= x1)
                   & (np.maximum(p[:, 1], q[:, 1]) + pad >= y0) & (np.minimum(p[:, 1], q[:, 1]) - pad <= y1))
        vis &= np.isfinite(length)
        idx = np.flatnonzero(vis)
        if idx.size == 0:
            return None
        if length[idx].max() <= 6.0 and idx.size == len(length):
            return scr
        if length[idx].max() <= 6.0:
            break
        # Subdivide every visible segment (vectorised); close each run of
        # neighbouring segments with its end point and a NaN break.
        n = np.clip(np.ceil(length[idx] / 5.0), 1, 200).astype(int)
        end = np.ones(len(idx), dtype=bool)
        end[:-1] = idx[1:] != idx[:-1] + 1
        cnt = n + 2 * end
        seg = np.repeat(np.arange(len(idx)), cnt)
        pos = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        e0, e1 = Es[idx][seg], Es[idx + 1][seg]
        Es = e0 + (e1 - e0) * pos / n[seg]
        Es[pos == n[seg] + 1] = np.nan
    # Final pass: keep only the visible pieces.
    rel = eph.orbit_points(body, t, Es)
    scr = cam.to_screen(rel + origin)
    return scr


PLANET_SIZE = 1.0     # one knob: 1.0 = new default, 1.5 = even bigger, 0.8 = smaller

def body_px(ui: UI, body: int, radius_m: float, scale: float) -> float:
    """On-screen radius: logarithmically exaggerated, never smaller than true."""
    exag = (7.0 + 5.0 * max(0.0, math.log10(radius_m / 1e6))) * ui.scale * PLANET_SIZE
    if body == SUN:
        exag = 22.0 * ui.scale * PLANET_SIZE
    return max(exag, radius_m * scale)

ASSET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "planets")
PLANET_STYLE = os.environ.get("PLANET_STYLE", "hybrid").strip().lower()
SPRITE_FILL = {SUN: 0.68, SATURN: 0.55}  # how much of the PNG the planet fills
DEFAULT_FILL = 0.78

SPIN = True        # False = planets stay still
SPIN_STEPS = 90        # how many angles the fallback turn is split into (more = smoother)
# Seconds per full turn. A negative number spins the planet backwards.
SPIN_SECONDS = {SUN: 45.0, MERCURY: 80.0, VENUS: -100.0, EARTH: 20.0, MOON: 60.0, MARS: 20.0,
                JUPITER: 9.0, SATURN: 10.0, URANUS: 16.0, NEPTUNE: 14.0, PLUTO: 70.0}

class WorldView:
    """Draws stars, orbits, the Sun and planets for a camera and a time."""

    def __init__(self, app):
        self.app = app
        self.back = SpaceBackground()
        self.glow = {}
        self.orbits = {}
        self.sprite_src = {}
        self.sprites = {}
        self.spin_src = {}

    def _sun_glow(self, r: int):
        r = max(4, min(220, int(r) // 2 * 2))
        img = self.glow.get(r)
        if img is None:
            size = r * 6
            img = pygame.Surface((size, size), pygame.SRCALPHA)
            for k in range(16, 0, -1):
                rr = r + 2 * r * k / 16
                a = int(3 + 60 * (1 - k / 16) ** 1.6)
                pygame.draw.circle(img, (255, 186, 70, a), (size // 2, size // 2), int(rr))
            self.glow[r] = img
        return img

    def _spin_frames(self, name: str):
        """The frames of a planet's spin sheet (<name>_spin.png), or False if it has none."""
        frames = self.spin_src.get(name)
        if frames is None:
            frames = False
            try:
                for folder in (os.path.join(ASSET_DIR, PLANET_STYLE), ASSET_DIR):
                    path = os.path.join(folder, name + "_spin.png")
                    if os.path.exists(path):
                        sheet = pygame.image.load(path).convert_alpha()
                        h = sheet.get_height()
                        n = sheet.get_width() // h
                        if n >= 2:
                            frames = [sheet.subsurface((i * h, 0, h, h)) for i in range(n)]
                        break
            except Exception:
                frames = False
            self.spin_src[name] = frames
        return frames
 
    def _sprite(self, b: int, ir: int):
        name = BODIES[b].name.lower()
        src = self.sprite_src.get(name)
        if src is None:
            try:
                src = None
                for folder in (os.path.join(ASSET_DIR, PLANET_STYLE), ASSET_DIR):
                    path = os.path.join(folder, name + ".png")
                    if os.path.exists(path):
                        src = pygame.image.load(path).convert_alpha()
                        break
                if src is None:
                    src = False                  # missing file: use the old circle
            except Exception:
                src = False
            self.sprite_src[name] = src
        if not src:
            return None
        frame, k, angle = src, 0, 0.0
        frames = self._spin_frames(name) if SPIN else None
        if frames:                               # a real spin sheet: pick the frame for this moment
            period = SPIN_SECONDS.get(b, 30.0)
            k = int(time.monotonic() / abs(period) * len(frames)) % len(frames)
            if period < 0:
                k = -k % len(frames)             # negative period = spins the other way
            frame = frames[k]
        elif SPIN and b != SATURN:               # no sheet: turn the flat picture (not Saturn's rings)
            period = SPIN_SECONDS.get(b, 30.0)
            k = int(time.monotonic() / abs(period) * SPIN_STEPS) % SPIN_STEPS
            if period < 0:
                k = -k % SPIN_STEPS
            angle = -360.0 * k / SPIN_STEPS
        size = int(2 * ir / SPRITE_FILL.get(b, DEFAULT_FILL))
        if size < 4 or size > 4000:
            return None
        img = self.sprites.get((name, size, k))
        if img is None:
            if len(self.sprites) > 2500:
                self.sprites.clear()
            if PLANET_STYLE in ("pixel", "hybrid"):
                img = pygame.transform.scale(frame, (size, size))        # crisp pixels
            else:
                img = pygame.transform.smoothscale(frame, (size, size))
            if angle and size <= 700:                                     # turn it (skip huge zoomed-in ones)
                img = pygame.transform.rotate(img, angle)
            self.sprites[(name, size, k)] = img
        return img

    def _orbit(self, eph: Ephemeris, body: int, t: float):
        key = (eph.version, body, int(t // (15 * DAY)))
        pts = self.orbits.get(key)
        if pts is None:
            if len(self.orbits) > 200:
                self.orbits.clear()
            pts = eph.orbit_polyline(body, t, 360)
            self.orbits[key] = pts
        return pts

    def draw(self, surf, cam: Camera, eph: Ephemeris, t: float, target: int = -1,
             labels: bool = True, highlight_alpha: float = 1.0, offsets: Optional[np.ndarray] = None):
        """offsets: how far each body has been pulled off its orbit right now
        (the bodies are drawn there; their orbit lines stay put)."""
        ui = self.app.ui
        self.back.draw(surf)
        clip = surf.get_clip()
        surf.set_clip(cam.rect)
        P = eph.positions(t)
        scr = cam.to_screen(P if offsets is None else P + offsets)
        # Orbits (drawn exactly through each body, at any zoom).
        k_emb = eph.mass[MOON] / (eph.mass[EARTH] + eph.mass[MOON])
        for b in range(1, N_BODIES):
            if not eph.alive[b]:
                continue
            parent = BODIES[b].parent
            origin = P[parent]
            if b == EARTH and eph.alive[MOON]:
                # Earth's line is the Earth-Moon barycentre's orbit; shift it so it
                # runs through Earth itself.
                origin = origin - k_emb * (P[MOON] - P[EARTH])
            k = _EMB if b == EARTH else ORBIT_OF_BODY.get(b)
            if k is None or float(eph._elements(t)[0][k]) * cam.scale < 6:
                continue
            key = (id(eph), eph.version, b, t, cam.scale, float(cam.center[0]), float(cam.center[1]),
                   cam._offset, tuple(cam.rect), float(origin[0]), float(origin[1]))
            pts = self.orbits.get(key)
            if pts is None:
                if len(self.orbits) > 64:
                    self.orbits.clear()
                pts = orbit_screen_points(eph, b, t, cam, origin)
                self.orbits[key] = pts
            if pts is None:
                continue
            col = lerp_color(BG, BODIES[b].color, 0.55 if b == target else 0.28)
            draw_polyline(surf, pts, col)
        # Bodies.
        drawn_labels = []
        w, h = surf.get_size()
        for b in range(N_BODIES):
            if not eph.alive[b]:
                continue
            x, y = scr[b]
            r = body_px(ui, b, eph.radius[b], cam.scale)
            if abs(x - w / 2) > w / 2 + 3 * r + 40 or abs(y - h / 2) > h / 2 + 3 * r + 40:
                continue
            if b == MOON and eph.alive[EARTH]:
                re = body_px(ui, EARTH, eph.radius[EARTH], cam.scale)
                if math.hypot(x - scr[EARTH, 0], y - scr[EARTH, 1]) < re + r + 2:
                    continue
            ix, iy, ir = int(x), int(y), max(1, int(r))
            if b == SUN and ir < 1500 and self._sprite(b, ir) is None:
                g = self._sun_glow(ir)
                surf.blit(g, g.get_rect(center=(ix, iy)))
            sprite = self._sprite(b, ir)
            if sprite is not None:
                surf.blit(sprite, sprite.get_rect(center=(ix, iy)))
            else:
                if b == SATURN:
                    pygame.draw.circle(surf, (196, 180, 140), (ix, iy), int(ir * 2.0), max(1, int(ir * 0.32)))
                pygame.draw.circle(surf, BODIES[b].color, (ix, iy), ir)
                if ir >= 6 and b != SUN:
                    sun_dir = scr[SUN] - scr[b]
                    n = math.hypot(*sun_dir) or 1.0
                    off = (-sun_dir[0] / n * ir * 0.35, -sun_dir[1] / n * ir * 0.35)
                    shade = lerp_color(BODIES[b].color, BG, 0.45)
                    pygame.draw.circle(surf, shade, (int(ix + off[0]), int(iy + off[1])), int(ir * 0.82))
                    pygame.draw.circle(surf, BODIES[b].color, (ix, iy), ir, max(1, ir // 6))      # a little shading for a sense of volume
            if b == target:
                pulse = 0.5 + 0.5 * math.sin(time.monotonic() * 4)
                rr = ir + ui.px(9 + 3 * pulse)
                col = lerp_color(BG, BAD, highlight_alpha)
                for k in range(4):
                    a0 = k * math.pi / 2 + math.pi / 4
                    pygame.draw.arc(surf, col, pygame.Rect(ix - rr, iy - rr, 2 * rr, 2 * rr),
                                    a0 - 0.45, a0 + 0.45, ui.px(2))
            if labels and b != SUN:
                lx, ly = x + r + ui.px(5), y - r - ui.px(13)
                if all(abs(lx - a) > ui.px(60) or abs(ly - c) > ui.px(14) for a, c in drawn_labels):
                    col = BAD if b == target else DIM
                    ui.blit(surf, BODIES[b].name, (lx, ly), "small", col, bold=(b == target))
                    drawn_labels.append((lx, ly))
        surf.set_clip(clip)
        return scr