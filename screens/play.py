"""The gameplay screen: aim, fire, watch, learn from the miss.
"""
from __future__ import annotations

import math
import time
from datetime import datetime
from typing import Callable, Dict, List, Optional, Tuple

from screens.tutorial import Tutorial

import numpy as np
import pygame

from physics import (
    AU,
    BODIES,
    BULLSEYE,
    DAY,
    Debris,
    EARTH,
    EPOCH_T,
    Ephemeris,
    Flight,
    G,
    LAUNCH_ALTITUDE,
    MIN_SHOT_DAMAGE,
    MOON,
    N_BODIES,
    OBSTACLE_INFO,
    OBSTACLE_SHORT,
    ORBIT_SIZE,
    Prediction,
    PreviewTrack,
    Runaway,
    SCORE_MIN_SPEED,
    SPARE_SHOT_POINTS,
    SUN,
    WIN_POINTS,
    ShotCalibrator,
    ShotParams,
    YEAR,
    binding_energy,
    date_to_t,
    efficiency_points,
    hermite,
    hitbox_radius,
    launch_states,
    level_score,
    no_launch_radius,
    prograde_angle,
    slug_radius,
    station_velocity,
)
from levels import (
    COMPUTE_BUDGET,
    HIT_ENERGY_SHARE,
    LEVELS,
    MASS_RANGE,
    MAX_WAIT,
    MISS_ENERGY_SHARE,
    PREVIEW_FRACTION,
    SHOTS_PER_LEVEL,
    SPEED_RANGE,
    stars_for,
)
from ui import (
    ACCENT,
    BAD,
    BG,
    Button,
    Camera,
    DIM,
    Dial,
    FAINT,
    GOLD,
    GOOD,
    KeyRepeat,
    MASS_REFS,
    PANEL,
    PANEL_EDGE,
    SI_MASS,
    SI_SPEED,
    SPIN_SECONDS,
    SPEED_REFS,
    Slider,
    TEXT,
    TRAJ_A,
    TRAJ_B,
    TextField,
    WARN,
    body_px,
    draw_polyline,
    draw_stars,
    fmt_date,
    fmt_dist,
    fmt_energy,
    fmt_mass,
    fmt_span,
    fmt_speed,
    lerp_color,
    parse_quantity,
    parse_ref,
    pick_unit,
)
from effects import Banner, Explosion
from juice import (BarChunks, DebrisLook, FloatText, RockBurst, ScoreGem, Shockwave, blit_glow, combo_color,
                   draw_combo_meter, draw_comet, draw_damage, draw_vignette, glow)
from style import TRICK_COLORS, find_tricks
from screens.base import Scene


OBSTACLE_COLORS = {"well": (255, 150, 70), "repulsor": (90, 220, 255), "sentinel": (255, 80, 90),
                   "twin": (190, 120, 255), "mine": (255, 200, 60)}
CANCEL_WINDOW = 0.25     # cancel only during the first 25% of the flight (tutorial is exempt)

def _qpx(r: float) -> int:
    """Glow radius rounded to a few sizes, so the glow cache stays small while zooming."""
    r = max(4, int(r))
    step = 4 if r < 40 else 16
    return (r // step) * step

ALIEN = [".....Y.....",
         ".....G.....",
         "...GGGGG...",
         "..GGGGGGG..",
         ".GGWWWWWGG.",
         ".GGWWKKWGG.",
         ".GGWWKKWGG.",
         ".GGGGGGGGG.",
         ".GGGKKKGGG.",
         "..GGGGGGG..",
         "..GG...GG.."]

class PlayScene(Scene):
    """One Level: Choose A Launch Site, Aim By Hand, Fire, Learn From The Miss."""

    def __init__(self, app, level_index: int, endless=None):
        super().__init__(app)
        self.level_index = level_index
        self.level = LEVELS[level_index]
        # Endless mode: the sector's target, with its obstacles in the sky.
        self.endless = endless
        self.sector = endless.current if endless is not None else None
        if self.sector is not None:
            self.level = self.sector.level
        self.T = self.level.target
        self.eph = Ephemeris()
        self.eph.obstacles = self.sector.field if self.sector is not None else None
        self.U0 = binding_energy(self.eph.mass[self.T], self.eph.radius[self.T])
        self.cam = Camera(app.screen.get_rect())
        self.t_min = EPOCH_T                  # earliest launch date (now)
        self.t_launch = EPOCH_T
        self.angle = 0.0                      # radians from the site's prograde
        self.speed = self.level.speed
        self.mass = 1e20
        self.speed_unit = pick_unit(self.speed, SPEED_REFS).key
        self.mass_unit = pick_unit(self.mass, MASS_REFS).key
        self.site: Optional[np.ndarray] = None   # None = Earth; else a station position
        self.placing = False
        self.shots_left = SHOTS_PER_LEVEL
        self.shots_fired = 0
        self.energy_spent = 0.0               # launch energy of every shot fired so far
        self.state = "aim"                    # aim | flight | outcome | knockout | result
        self.pred: Optional[Prediction] = None          # the full (hidden) flight
        self.preview_shown: Optional[PreviewTrack] = None   # tracking line on screen
        self.preview_job: Optional[PreviewTrack] = None     # tracking line being computed
        self.dirty_at = 0.0
        self.fire_pending = False
        self.calib: Optional[ShotCalibrator] = None    # sizing the shot after FIRE
        self.history: List[dict] = []
        self.hit_target = False
        self.wait_time = 0.0
        self.keyrep = KeyRepeat()
        self.drag_start = None
        self.dragging = False
        self.banner: Optional[Banner] = None
        self.effects: List[Tuple[Explosion, Callable[[], np.ndarray]]] = []
        self.debris: List[Debris] = []
        self.runaways: List[Runaway] = []
        self.knock: Optional[dict] = None
        self.pull_mask: Optional[np.ndarray] = None
        self.pull_dom = -1
        self.rewind: Optional[dict] = None
        self.flash = 0.0
        self.obstacle_events: list = []
        self._pull_q = 0.0                    # how hard the obstacles grip the shot right now (0..1)
        self.result = None
        self.result_rate = 1.5 * DAY
        self.paused = False
        self.help_open = False

        if level_index == 0 and endless is None and not app.save.moon_tutorial_completed:
            app.show_help(lock=True)
        self.is_tutorial = level_index == 0 and endless is None and not app.save.moon_tutorial_completed
        self.hints_on = endless is None and level_index <= 2     # Moon, Venus, Mars
        self.hints_done = set()
        self.ff_learned_now = False
        self.toast = ("", 0.0)
        self.world_t = self.t_launch
        self.overlay_buttons: List[Button] = []
        self.focus: Optional[TextField] = None
        self.outcome_win = False
        # Juice: trick shots, combo, score gems, integrity ghost, pre-impact brace.
        self.style_total = 0                  # trick points banked this level
        self.flight_tricks: List = []         # every trick of the shot in the air
        self.shot_tricks: List = []           # ... the ones not yet called out
        self.trick_chain = 0
        self.trick_points = 0                 # called out so far this flight
        self.ui_fx: List = []                 # screen-space particles (gems, chunks)
        self.callouts: List[dict] = []        # trick names, big in the middle of the screen
        self.hp_seen = 1.0
        self.hp_ghost = 1.0
        self.hp_hold = 0.0
        self._card_bar: Optional[pygame.Rect] = None
        self._score_pos: Optional[Tuple[int, int]] = None
        start_score = float(endless.total) if endless is not None else 0.0
        self.score_shown = self.score_goal = start_score
        self.score_kick = 0.0
        self.combo_kick = 0.0
        self.brace = 0.0                      # how strongly the slow-motion look is on (0..1)
        self.braced = False                   # the shot in the air is in its pre-impact slow motion
        self.brace_age = 0.0                  # real seconds since the slow motion began
        self._brace_focus: Optional[Tuple[float, float]] = None
        self.clock = 0.0                      # game-time clock for pulses (slows with slow motion)
        self.result_age = 0.0
        self._revealed = set()
        if endless is not None and getattr(endless, "best_before", None) is None:
            endless.best_before = dict(app.save.endless_best)
        self._make_widgets()
        self.layout()
        self.view_overview(snap=True)
        self._invalidate()
        self.sling = None                     # where a slingshot pull started (screen px)
        self.fx: List = []                    # shockwaves and floating callouts
        self.hitstop = 0.0                    # freeze-frame on impact (s)
        self.slowmo = 0.0                     # slow motion after a planet shatters (s)
        self.dmg_dir: Dict[int, Tuple[float, float]] = {}   # impact side, screen coords
        self.assists: List[Tuple[float, int]] = []          # (time, body) gravity assists
        self.sling_pos = None
        self.tutorial = None   
        self.ff_used = 0.0               # simple mode: no step-by-step text
        self.pan_used = False
        self.mass_used = False
        self.miss_freeze = False
        self.weak_hit = False
        self.miss_done = False
        if self.sector is not None:
            self._sector_intro()
            endless.prepare(endless.n + 1)    # build the next sector while this one is played

    def _sector_intro(self):
        sec = self.sector
        name = BODIES[self.T].name
        if sec.new_kinds:
            title, desc = OBSTACLE_INFO[sec.new_kinds[0]]
            sub = f"NEW: {title} - {desc}"
        else:
            sub = f"{len(sec.field.items)} obstacles guard {name}. They bend your shot, not the planets."
        self.banner = Banner(f"SECTOR {sec.n}: {name.upper()}", sub, GOLD, 5.0)

    def _weak_open(self):
        return self.weak_hit and self.state == "outcome" and self.outcome_age > 1.5

    def _draw_weak_popup(self, surf):
        ui = self.app.ui
        ui.veil(surf, (4, 6, 14, 150))
        box = pygame.Rect(0, 0, ui.px(600), ui.px(230))
        box.center = surf.get_rect().center
        ui.panel(surf, box, PANEL, 250, None)
        blink = int(time.monotonic() * 2) % 2
        pygame.draw.rect(surf, GOLD if blink else (255, 110, 180), box, ui.px(4))

        s = ui.px(11)                                    # размер одного "пикселя"
        colors = {"G": GOOD, "W": (255, 255, 255), "K": (20, 20, 40), "Y": GOLD}
        for row, line in enumerate(ALIEN):
            for col, ch in enumerate(line):
                if ch in colors:
                    x = box.x + ui.px(24) + col * s
                    y = box.y + ui.px(50) + row * s - blink * ui.px(4)
                    pygame.draw.rect(surf, colors[ch], (x, y, s, s))

        name = BODIES[self.T].name
        if self.T == MOON:
            name = "the Moon"
        text = (f"You know, if you throw a speck of dust at {name}, it won't even feel it. "
                f"{name[0].upper() + name[1:]} is MUCH bigger. "
                "Maybe make your shot heavier? XoXo")
        y = box.y + ui.px(30)
        for line in ui.wrap(text, "h2", box.w - ui.px(190)):
            ui.blit(surf, line, (box.x + ui.px(170), y), "h2", TEXT)
            y += ui.px(28)
        ui.blit(surf, "click or press any key", (box.right - ui.px(20), box.bottom - ui.px(16)),
                "small", DIM, anchor="bottomright")

    # ----------------------------------------------------------- widgets

    def _make_widgets(self):
        app = self.app
        self.speed_slider = Slider(*SPEED_RANGE, self.speed, self._set_speed)
        self.mass_slider = Slider(*MASS_RANGE, self.mass, self._set_mass)
        self.dial = Dial(self._set_world_angle)
        self.f_speed = TextField(lambda: fmt_speed(self.speed, 5, self.speed_unit), self._type_speed)
        self.f_mass = TextField(lambda: fmt_mass(self.mass, 5, self.mass_unit), self._type_mass)
        self.f_angle = TextField(lambda: f"{math.degrees(self.angle):+.4f} deg", self._type_angle)
        self.f_date = TextField(lambda: fmt_date(self.t_launch), self._type_date)
        self.fields = [self.f_speed, self.f_mass, self.f_angle, self.f_date]
        self.btn_date = [Button("-30d", lambda: self._shift_date(-30 * DAY), size="small"),
                         Button("-1d", lambda: self._shift_date(-DAY), size="small"),
                         Button("+1d", lambda: self._shift_date(DAY), size="small"),
                         Button("+30d", lambda: self._shift_date(30 * DAY), size="small")]
        self.btn_wait = Button("WAIT", lambda: None, size="small", hint="hold W", hold=True)
        self.btn_earth = Button("EARTH", self.use_earth, "normal", hint="E", size="small")
        self.btn_station = Button("STATION", self.start_placing, "normal", hint="P", size="small")
        self.btn_fire = Button("FIRE", self.fire, "fire", hint="Space", size="h2")
        self.btn_menu = Button("MENU", self.open_pause, "ghost", hint="Esc", size="small")
        self.btn_help = Button("HELP", self.open_help, "ghost", hint="H", size="small")
        self.btn_cancel = Button("CANCEL SHOT", self.cancel_shot, "normal", hint="C", size="small")

        self.btn_help_close = Button(
            "GOT IT — LET'S PLAY",
            self.close_help,
            "primary",
            size="h2"
        )
        self.widgets = ([self.speed_slider, self.mass_slider, self.dial, self.btn_wait,
                         self.btn_earth, self.btn_station, self.btn_fire] + self.btn_date)

    def layout(self):
        """Simple mode: the map fills the window.  A small floating card in the
        top-right shows the target, your shot and the last miss; pause and
        help are icons top-left.  Aiming is a slingshot drag on the map."""
        ui = self.app.ui
        r = self.app.screen.get_rect()
        self.top_h = 0
        self.cam.rect = pygame.Rect(0, 0, r.w, r.h)
        s = ui.px(40)
        self.btn_menu.rect = pygame.Rect(ui.px(12), ui.px(12), s, s)
        self.btn_menu.label = ""          # drawn as a pause icon
        self.btn_menu.hint = ""
        self.btn_help.rect = pygame.Rect(ui.px(12) + s + ui.px(8), ui.px(12), s, s)
        self.btn_help.label = "?"
        self.btn_help.hint = ""
        self.btn_help.size = "h2"
        self.btn_help.style = "normal"
        w = min(ui.px(290), r.w // 3)
        self.card = pygame.Rect(r.right - w - ui.px(12), ui.px(12), w, ui.px(250))
        self.btn_cancel.rect = pygame.Rect(0, 0, ui.px(190), ui.px(38))
        self.btn_cancel.rect.midbottom = (r.centerx, r.bottom - ui.px(18))

    # Bottom panel: mass slider + "how to shoot" text
        bw = min(ui.px(820), r.w - ui.px(40))
        self.bottom = pygame.Rect(0, 0, bw, ui.px(110))
        self.bottom.midbottom = (r.centerx, r.bottom - ui.px(14))
        self.mass_slider.rect = pygame.Rect(self.bottom.x + ui.px(28), self.bottom.y + ui.px(62),
                                    int(bw * 0.36), ui.px(10))
        
        # Help window
        help_w = min(ui.px(620), r.w - ui.px(40))
        help_h = min(ui.px(440), r.h - ui.px(40))

        self.help_panel = pygame.Rect(0, 0, help_w, help_h)
        self.help_panel.center = r.center

        button_w = min(ui.px(240), help_w - ui.px(40))
        button_h = ui.px(46)

        self.btn_help_close.rect = pygame.Rect(
            0, 0, button_w, button_h
        )

        self.btn_help_close.rect.centerx = self.help_panel.centerx
        self.btn_help_close.rect.bottom = self.help_panel.bottom - ui.px(24)


        self._layout_overlay()

    def _old_layout(self):
        """The previous panel layout (not used in simple mode)."""
        ui = self.app.ui
        r = self.app.screen.get_rect()
        self.top_h = ui.px(50)
        pw = min(ui.px(380), r.w // 3)
        self.panel = pygame.Rect(r.w - pw - ui.px(10), self.top_h + ui.px(8), pw,
                                 r.h - self.top_h - ui.px(18))
        self.cam.rect = pygame.Rect(0, self.top_h, self.panel.x - ui.px(6), r.h - self.top_h)
        self.btn_menu.rect = pygame.Rect(ui.px(10), ui.px(9), ui.px(98), ui.px(32))
        self.btn_help.rect = pygame.Rect(ui.px(114), ui.px(9), ui.px(90), ui.px(32))
        p = self.panel.inflate(-ui.px(32), 0)
        x, w = p.x, p.w
        fw = int(w * 0.5)                       # width of the typed-value boxes
        fh = ui.px(26)
        # Natural heights; on short windows the gaps shrink, then the dial.
        avail = self.panel.h - ui.px(20)
        fixed = ui.px(70 + 56 + 16 + 62 + 62 + 34 + 58 + 18 + 70 + 52)
        n_gaps = 8
        dial, gap = ui.px(96), ui.px(12)
        need = fixed + dial + n_gaps * gap
        if need > avail:
            gap = max(ui.px(3), (avail - fixed - dial) // n_gaps)
            need = fixed + dial + n_gaps * gap
        if need > avail:
            dial = max(ui.px(60), dial - (need - avail))
        y = self.panel.y + ui.px(12)
        self.y_target = y
        y += ui.px(70) + gap
        self.y_site = y
        half = (w - ui.px(8)) // 2
        self.btn_earth.rect = pygame.Rect(x, y + ui.px(18), half, ui.px(28))
        self.btn_station.rect = pygame.Rect(x + half + ui.px(8), y + ui.px(18), half, ui.px(28))
        self.y_site_status = y + ui.px(50)
        y += ui.px(56) + gap
        self.y_shot = y
        y += ui.px(16) + gap // 2
        self.y_speed = y
        self.f_speed.rect = pygame.Rect(p.right - fw, y - ui.px(3), fw, fh)
        self.speed_slider.rect = pygame.Rect(x, y + ui.px(30), w, ui.px(12))
        y += ui.px(62) + gap
        self.y_mass = y
        self.f_mass.rect = pygame.Rect(p.right - fw, y - ui.px(3), fw, fh)
        self.mass_slider.rect = pygame.Rect(x, y + ui.px(30), w, ui.px(12))
        y += ui.px(62) + gap
        self.y_dir = y
        self.dial.rect = pygame.Rect(x + ui.px(14), y + ui.px(34), dial, dial)
        self.f_angle.rect = pygame.Rect(p.right - fw, y - ui.px(3), fw, fh)
        y += ui.px(34) + dial + gap
        self.y_date = y
        self.f_date.rect = pygame.Rect(p.right - fw, y - ui.px(3), fw, fh)
        bw = (w - ui.px(4) * 5) // 6
        yy = y + ui.px(30)
        for k, b in enumerate(self.btn_date):
            b.rect = pygame.Rect(x + k * (bw + ui.px(4)), yy, bw, ui.px(28))
        self.btn_wait.rect = pygame.Rect(x + 4 * (bw + ui.px(4)), yy, bw * 2 + ui.px(4), ui.px(28))
        y += ui.px(58) + gap
        self.y_last = y
        self.btn_fire.rect = pygame.Rect(x, self.panel.bottom - ui.px(58), w, ui.px(48))
        self._layout_overlay()

    # ----------------------------------------------------------- parameters

    def _params(self) -> ShotParams:
        site = None if self.site is None else (float(self.site[0]), float(self.site[1]))
        return ShotParams(self.t_launch, self.angle, self.speed, self.mass, site)

    def _invalidate(self):
        """The shot changed: the full flight must be recomputed.  The tracking
        line on screen stays until its replacement is ready."""
        self.pred = None
        self.calib = None
        self.dirty_at = time.monotonic()

    def _set_speed(self, v):
        v = float(min(max(v, SPEED_RANGE[0]), SPEED_RANGE[1]))
        if v != self.speed:
            self.speed = v
            self.speed_slider.value = v
            self.speed_unit = pick_unit(v, SPEED_REFS, self.speed_unit).key
            self._invalidate()

    def _set_mass(self, m):
        m = float(min(max(m, MASS_RANGE[0]), MASS_RANGE[1]))
        if m != self.mass:
            self.mass_used = True
            self.mass = m
            self.mass_slider.value = m
            self.mass_unit = pick_unit(m, MASS_REFS, self.mass_unit).key
            self._invalidate()

    def _set_angle(self, a):
        a = (a + math.pi) % (2 * math.pi) - math.pi
        if a != self.angle:
            self.angle = a
            self._invalidate()

    def _set_world_angle(self, world):
        self._set_angle(world - prograde_angle(self.eph, self.t_launch, self.site))

    def _set_date(self, t):
        t = min(max(t, self.t_min), self.t_min + MAX_WAIT)
        if t != self.t_launch:
            self.t_launch = t
            self._invalidate()

    def _shift_date(self, dt):
        self._set_date(self.t_launch + dt)

    # Typed values -------------------------------------------------------

    def _type_speed(self, text: str) -> Optional[str]:
        v, unit = parse_ref(text, SPEED_REFS, self.speed_unit, SI_SPEED)
        if v is None:
            return "Speed: e.g. 2 (in the unit shown), 1.5 x ISS, 0.8 x earth, 3 bullets"
        if not SPEED_RANGE[0] <= v <= SPEED_RANGE[1]:
            return (f"Speed must be between {fmt_speed(SPEED_RANGE[0])} "
                    f"and {fmt_speed(SPEED_RANGE[1])}")
        self.speed_unit = unit
        self._set_speed(v)
        return None

    def _type_mass(self, text: str) -> Optional[str]:
        m, unit = parse_ref(text, MASS_REFS, self.mass_unit, SI_MASS)
        if m is None:
            return "Mass: e.g. 2 (in the unit shown), 0.5 moons, 3 mars, 0.01 jupiter, 40 oceans"
        if not MASS_RANGE[0] <= m <= MASS_RANGE[1]:
            return f"Mass must be between {fmt_mass(MASS_RANGE[0])} and {fmt_mass(MASS_RANGE[1])}"
        self.mass_unit = unit
        self._set_mass(m)
        return None

    def _type_angle(self, text: str) -> Optional[str]:
        v = parse_quantity(text, {"": 1.0, "deg": 1.0, "d": 1.0, "o": 1.0}, "deg")
        if v is None:
            return "Direction: degrees from prograde, e.g. -37.125"
        self._set_angle(math.radians(v))
        return None

    def _type_date(self, text: str) -> Optional[str]:
        text = text.strip()
        try:
            if "-" in text[1:]:
                t = date_to_t(datetime.strptime(text, "%Y-%m-%d"))
            else:
                t = self.t_min + float(text.lstrip("+").rstrip("dD ").strip()) * DAY
        except (ValueError, OverflowError):
            return "Date: YYYY-MM-DD, or +days after the earliest date"
        if t < self.t_min - 1:
            return f"Earliest launch is {fmt_date(self.t_min)}"
        self._set_date(t)
        return None

    # Launch site ----------------------------------------------------------

    def use_earth(self):
        if self.state == "aim":
            self.placing = False
            if self.site is not None:
                self.site = None
                self._invalidate()

    def start_placing(self):
        if self.state == "aim":
            self.placing = not self.placing
            if self.placing:
                self._toast("Click the map to place the launch station (outside the red zone).", 4)
                if self.eph.alive[self.T] and self.T != MOON:
                    P = self.eph.positions(self.t_launch)
                    zone = no_launch_radius(self.eph.radius[self.T], self.T)
                    self.cam.frame([P[self.T] - 2.2 * zone, P[self.T] + 2.2 * zone])

    def station_problem(self, pos, t=None) -> Optional[str]:
        """Why a station can't be at pos at time t (None if it can)."""
        t = self.t_launch if t is None else t
        P = self.eph.positions(t)
        if float(np.hypot(*pos)) < 0.05 * AU:
            return "Too close to the Sun."
        if self.eph.alive[self.T]:
            zone = no_launch_radius(self.eph.radius[self.T], self.T)
            if float(np.hypot(*(pos - P[self.T]))) < zone:
                return f"Inside {BODIES[self.T].name}'s no-launch zone ({fmt_dist(zone)})."
        for b in range(1, N_BODIES):
            if self.eph.alive[b] and float(np.hypot(*(pos - P[b]))) < 2 * hitbox_radius(self.eph.radius[b], b, b == self.T):
                return f"Too close to {BODIES[b].name}."
        return None

    def place_station(self, pos):
        why = self.station_problem(pos)
        if why:
            self._toast(why + " Pick another spot.", 3)
            self.app.sounds.play("fail")
            return
        self.site = np.asarray(pos, dtype=float)
        self.placing = False
        self._invalidate()
        self.app.sounds.play("click")

    def escape_speed(self) -> float:
        rs = slug_radius(self.mass)
        return math.sqrt(2 * G * (self.eph.mass[EARTH] + self.mass) /
                         (self.eph.radius[EARTH] + LAUNCH_ALTITUDE + rs))

    def site_pos(self, t=None) -> np.ndarray:
        if self.site is not None:
            return self.site
        return self.eph.positions(self.t_launch if t is None else t)[EARTH]

    # ----------------------------------------------------------- actions

    def fire(self):
        if self.state != "aim":
            return
        if self.is_tutorial and not self.pan_used:
            self._toast("First, right-click and drag to move the map!", 3)
            return
        if self.focus is not None:
            self._commit_focus()
        if self.site is not None:
            why = self.station_problem(self.site)
            if why:
                self._toast(f"Can't fire from here: {why}", 4)
                return
        if self.pred is None or not self.pred.done:
            self.fire_pending = True
            if self.pred is None:
                self.pred = Prediction(self.eph, self.T, self._params(), self.level.horizon)
            return
        self._start_flight()

    def view_overview(self, snap=False):
        P = self.eph.positions(self.t_launch)
        pts = [P[SUN], self.site_pos()]
        if self.eph.alive[self.T]:
            pts.append(P[self.T])
            if self.T != MOON:
                # Also where the target is heading over the next while.
                ahead = min(self.level.horizon, 0.25 * 2 * math.pi * math.sqrt(
                    ORBIT_SIZE[self.T] ** 3 / (G * BODIES[SUN].mass)))
                pts += list(self.eph.positions(self.t_launch + np.linspace(0, ahead, 12))[:, self.T])
            fld = self.eph.obstacles
            if fld is not None and fld.n:
                pts += list(fld.positions(P, self.t_launch))
            # ...and where your last shot passed it, so the miss marker is in view.
            if self.history and self.history[-1]["t0"] >= self.t_min:
                pred = self.history[-1]["pred"]
                if pred.kind != "hit" and math.isfinite(pred.t_closest):
                    pts += [pred.closest_pos, self.eph.positions(pred.t_closest)[self.T]]
        if self.T == MOON and self.site is None:
            self.cam.frame([P[EARTH] - 4.3e8, P[EARTH] + 4.3e8], snap=snap)
        else:
            self.cam.frame(pts, margin=0.1, snap=snap)

    def view_body(self, b, half):
        P = self.eph.positions(self.world_t)
        self.cam.frame([P[b]], min_half=half)

    # ----------------------------------------------------------- flight

    def _pulled_bodies(self, pred: Prediction) -> np.ndarray:
        """Bodies the shot really moves (the ones _resolve will apply its
        gravity to): a 0/1 mask over bodies."""
        t_end = pred.t_out
        _, V = self.eph.state(t_end)
        kick = pred.kick_at(t_end)
        mask = np.zeros(N_BODIES)
        for i in range(1, N_BODIES):
            if i == EARTH or not self.eph.alive[i]:
                continue
            parent = BODIES[i].parent
            if (i == pred.hit_body or float(np.hypot(*kick[i]))
                    >= 0.01 * float(np.hypot(*(V[i] - V[parent])))):
                mask[i] = 1.0
        return mask

    def flight_offsets(self) -> Optional[np.ndarray]:
        """During the flight: how far each body has been pulled so far."""
        if self.state != "flight" or self.pull_mask is None or not self.pull_mask.any():
            return None
        return self.flight_pred.displacement(self.flight_t) * self.pull_mask[:, None]

    def shot_shift(self, t: float) -> np.ndarray:
        """The shot is integrated relative to the body it is dealing with;
        when that body is being pulled, the shot moves with it."""
        if self.pull_dom < 0:
            return np.zeros(2)
        return self.flight_pred.displacement(t)[self.pull_dom]

    def _start_flight(self):
        pred = self.pred
        self.eph_before = self.eph.copy()
        self.pull_mask = self._pulled_bodies(pred)
        mags = np.hypot(*pred.displacement(pred.t_out).T) * self.pull_mask
        self.pull_dom = int(np.argmax(mags)) if mags.max() > 0 else -1
        self.fire_pending = False
        self.placing = False
        self.shots_left -= 1
        self.shots_fired += 1
        self.shot_energy = 0.5 * pred.params.mass * max(pred.params.speed, SCORE_MIN_SPEED) ** 2
        self.energy_spent += self.shot_energy
        self.flight_pred = pred
        eph, T = self.eph, self.T
        ts, rs, vs = pred.path()
        t0, t_end = float(ts[0]), max(float(pred.t_play_end), float(ts[0]) + 60.0)
        self.flight_t0, self.flight_t1 = t0, t_end
        # Playback at an even pace, so you can follow it; only the final
        # approach (the last few hitbox-widths) is slowed down and zoomed.
        body = pred.hit_body if pred.hit_body >= 0 and pred.hit_body not in (SUN, EARTH) else T
        H = hitbox_radius(eph.radius[body], body, body == T) if eph.alive[body] else AU
        if pred.kind in ("hit", "other"):
            t_enc = pred.t_hit
        elif math.isfinite(pred.t_closest) and pred.closest < 6 * H:
            t_enc = pred.t_closest
        else:
            t_enc = None
        self.flight_focus = body if t_enc is not None and eph.alive[body] else -1
        segs = [(t0, t_end, 5.5)]
        if t_enc is not None:
            sel = ts <= t_enc
            t_app = t0
            if sel.sum() > 1 and eph.alive[body]:
                d = np.hypot(*(rs[sel] - eph.positions(ts[sel])[:, body]).T)
                far = np.flatnonzero(d > 5 * H)
                if far.size:
                    t_app = float(ts[sel][far[-1]])
            if t_app - t0 > 0.05 * (t_end - t0):
                segs = [(t0, t_app, 4.5), (t_app, t_end, 2.6)]
        self.segments = [(a, b, d) for a, b, d in segs if b - a > 1.0] or [(t0, t_end, 4.0)]
        self.seg_tables = self._playback_tables(self.segments)
        self.play_seg = 0
        self.play_age = 0.0
        self.flight_t = t0
        self.state = "flight"
        self.ff_learned_now = False
        # One steady camera for the cruise: launch site, the whole shot path
        # and the target's path over the same time.
        tt = np.linspace(t0, t_end, 60)
        shown = rs[ts <= t_end + 1.0]                    # only the part you will watch
        pts = [shown[:: max(1, len(shown) // 120)], [self.site_pos(t0)]]
        if eph.alive[T]:
            pts.append(eph.positions(tt)[:, T])
        self.cam.frame(np.vstack(pts), margin=0.08)
        # Launch kick: punch-in, shake, flash, a shockwave and sparks off the site.
        ui = self.app.ui
        power = self._power(pred.params.speed)
        site = self.site_pos(t0).copy()
        self.app.sounds.play("launch")
        self.cam.shake = ui.px(4 + 10 * power)
        self.cam.punch(0.12 * power)
        self.flash = max(self.flash, 0.08 + 0.18 * power)
        self.fx.append(Shockwave(lambda p=site: p, (170, 220, 255), ui.px(60 + 90 * power), 0.55))
        self.effects.append((Explosion(ui, (120, 190, 255), "small", seed=self.shots_fired),
                             lambda p=site: p))
        self.assists = []                    # planet assists are tricks now
        self.flight_tricks = find_tricks(pred, eph, T)
        self.shot_tricks = list(self.flight_tricks)
        self.trick_chain = 0
        self.trick_points = 0
        self.braced = False
        self.brace_age = 0.0
        self.obstacle_events = self._obstacle_encounters(pred)
        self._pull_q = 0.0

    # ------------------------------------------------- obstacles in flight

    def _obstacle_ref(self, fallback_v: float = 20e3):
        """(arrival speed, hitbox size) the sector's obstacles were tuned for."""
        fld = self.eph.obstacles
        H = fld.h_ref or hitbox_radius(self.eph.radius[self.T], self.T)
        return (fld.v_ref or fallback_v), H

    def _obstacle_encounters(self, pred) -> list:
        """Walk the real (integrated) flight path and find each pass through an
        obstacle's grip: where it starts and ends, which obstacle pulled
        hardest, and what it did to the shot - the turn of its velocity and
        its change of speed, both measured relative to the target (what the
        target will feel)."""
        fld = self.eph.obstacles
        if fld is None or not fld.n:
            return []
        ts, rs, vs = pred.path()
        if len(ts) < 3:
            return []
        P = self.eph.positions(ts)
        O = fld.positions_many(P, ts)                         # (m, n, 2)
        if O.shape[0] != len(ts):
            O = np.swapaxes(O, 0, 1)
        d = O - rs[:, None, :]
        r2 = np.einsum("mnj,mnj->mn", d, d) + fld.soft2[None]
        _, V = self.eph.state(ts)
        vrel = vs - V[:, self.T]
        v_ref, H = self._obstacle_ref(float(np.median(np.hypot(*vrel.T))))
        q = np.abs(fld.gm)[None] / r2 * H / (v_ref * v_ref)   # pull, in units of "bends a shot at speed v by 1 rad per hitbox"
        grip = q.max(axis=1) >= 0.12
        events = []
        k = 0
        m = len(ts)
        while k < m:
            if not grip[k]:
                k += 1
                continue
            i0 = k
            while k < m and grip[k]:
                k += 1
            i1 = k - 1
            a, b = max(0, i0 - 1), min(m - 1, i1 + 1)
            dom = int(np.argmax(q[i0:i1 + 1].max(axis=0)))
            peak = i0 + int(np.argmax(q[i0:i1 + 1, dom]))
            va, vb = vrel[a], vrel[b]
            turn = math.degrees(math.atan2(va[0] * vb[1] - va[1] * vb[0], va[0] * vb[0] + va[1] * vb[1]))
            dv = float(np.hypot(*vb) - np.hypot(*va))
            events.append({"t_in": float(ts[i0]), "t_peak": float(ts[peak]), "t_out": float(ts[b]),
                           "obs": dom, "turn": turn, "dv": dv, "v_in": float(np.hypot(*va)),
                           "strength": float(q[peak, dom]), "end": b >= m - 1, "stage": 0})
        return events

    def _obstacle_flight_fx(self):
        """Play the obstacle encounters as the shot reaches them: a dip into
        slow motion going in, a jolt at the closest pass, and what it did to
        the shot coming out."""
        ui = self.app.ui
        fld = self.eph.obstacles
        t = self.flight_t
        for ev in self.obstacle_events:
            o = fld.items[ev["obs"]]
            col = OBSTACLE_COLORS[o.kind]
            if ev["stage"] == 0 and t >= ev["t_in"]:
                ev["stage"] = 1
                if ev["strength"] > 0.25 and not self.braced:
                    self.slowmo = max(self.slowmo, 0.5 + min(0.9, ev["strength"]))   # bullet time through the pass
                    self.app.sounds.play("pulse")
            if ev["stage"] == 1 and t >= ev["t_peak"]:
                ev["stage"] = 2
                i = ev["obs"]
                where = lambda i=i: self.eph.obstacles.positions(self.eph.positions(self.world_t), self.world_t)[i]
                self.fx.append(Shockwave(where, col, ui.px(70 + 90 * min(1.0, ev["strength"])), 0.6, 3))
                self.cam.shake = max(self.cam.shake, ui.px(2 + 7 * min(1.0, ev["strength"])))
                self.cam.punch(0.03 + 0.05 * min(1.0, ev["strength"]))
            if ev["stage"] == 2 and t >= ev["t_out"]:
                ev["stage"] = 3
                if ev["end"]:
                    continue                                   # swallowed / struck: that has its own show
                turn, dv = abs(ev["turn"]), ev["dv"]
                if dv > 0.08 * ev["v_in"]:
                    text = f"SLINGSHOT +{dv / 1e3:.1f} km/s"
                elif dv < -0.08 * ev["v_in"]:
                    text = f"BRAKED {dv / 1e3:.1f} km/s"
                elif turn >= 4:
                    text = f"{'PUSHED' if o.kind == 'repulsor' else 'BENT'} {turn:.0f}\u00b0"
                else:
                    continue
                p = self.flight_pred.position(t) + self.shot_shift(t)
                self.fx.append(FloatText(text, lambda q=p.copy(): q, col, "h1", 2.2, 70))

    # The breath before impact (a shot about to hit the target): playback
    # sinks to BRACE_FLOOR of its speed within BRACE_EASE seconds and stays
    # there, so the last stretch takes about BRACE_REAL seconds of real time.
    BRACE_REAL = 1.6
    BRACE_FLOOR = 0.15
    BRACE_EASE = 0.12

    def _brace_scale(self) -> float:
        """How fast game time runs right now: 1 normally, much slower while bracing."""
        if self.state != "flight" or not self.braced:
            return 1.0
        f = self.BRACE_FLOOR
        return f + (1.0 - f) * math.exp(-self.brace_age / self.BRACE_EASE)

    def _brace_lead(self) -> float:
        """Screen seconds of normal-speed playback the slowed stretch covers."""
        f, e, d = self.BRACE_FLOOR, self.BRACE_EASE, self.BRACE_REAL
        return f * d + (1.0 - f) * e * (1.0 - math.exp(-d / e))

    @staticmethod
    def _playback_tables(segments, launch_ramp: float = 0.45, brake: float = 0.9, n: int = 400):
        """Smooth playback: (screen seconds, world time) tables, one per segment.

        Each segment still covers exactly its world-time span in its screen
        duration, but the playback speed changes smoothly: the shot eases off
        the launch pad, and the cruise brakes into the slower final approach
        instead of the speed dropping in one frame."""
        def smooth(x):
            x = np.clip(x, 0.0, 1.0)
            return x * x * (3 - 2 * x)

        tables = []
        for i, (a, b, d) in enumerate(segments):
            tau = np.linspace(0.0, d, n)
            span = b - a
            h = np.ones(n)                           # 1 = cruising at full segment speed
            edge = np.zeros(n)                       # the speed it eases from / to at the edges
            if i == 0:                               # ease off the launch pad from standstill
                r = min(launch_ramp, 0.3 * d)
                h = np.minimum(h, smooth(tau / r))
            if i + 1 < len(segments):               # brake to the next segment's speed
                a2, b2, d2 = segments[i + 1]
                v_next = (b2 - a2) / d2
                r = min(brake, 0.4 * d)
                w = 1 - smooth((d - tau) / r)       # 0 before the brake, 1 at the end
                h = np.minimum(h, 1 - w)
                edge = v_next * w
            # Speed v = V h + edge; solve V so the segment covers its span exactly.
            def integral(y):
                return float(np.sum((y[1:] + y[:-1]) * np.diff(tau)) / 2)
            V = (span - integral(edge)) / max(integral(h), 1e-12)
            if V <= 0:                               # can't brake that hard: stay linear
                tables.append((np.array([0.0, d]), np.array([a, b])))
                continue
            v = V * h + edge
            cum = np.concatenate([[0.0], np.cumsum((v[1:] + v[:-1]) * np.diff(tau) / 2)])
            cum *= span / max(cum[-1], 1e-12)
            tables.append((tau, a + cum))
        return tables

    def _find_assists(self, pred: Prediction, t0: float, t_end: float) -> List[Tuple[float, int]]:
        """Close passes that really bend the shot (the hyperbolic deflection
        angle of the flyby is over 12 degrees): (time, body), in order."""
        ts, rs, vs = pred.path()
        sel = (ts > t0 + 2 * DAY) & (ts <= t_end)
        if sel.sum() < 3:
            return []
        ts_, rs_, vs_ = ts[sel], rs[sel], vs[sel]
        P = self.eph.positions(ts_)
        out = []
        for b in range(1, N_BODIES):
            if not self.eph.alive[b] or b == self.T:
                continue
            d = np.hypot(*(rs_ - P[:, b]).T)
            i = int(np.argmin(d))
            if i == 0 or i == len(d) - 1:
                continue                                  # not a real pass
            if pred.hit_body == b and abs(ts_[i] - pred.t_hit) < DAY:
                continue                                  # it hit it, no assist
            _, V = self.eph.state(float(ts_[i]))
            v = float(np.hypot(*(vs_[i] - V[b])))
            mu = G * self.eph.mass[b]
            delta = 2 * math.asin(1.0 / (1.0 + d[i] * v * v / mu))
            if math.degrees(delta) > 12:
                out.append((float(ts_[i]), b))
        return sorted(out)

    def _miss_should_freeze(self) -> bool:
        """Levels 1-3: a missed shot stops time until the player has cancelled once."""
        pred = self.flight_pred
        return (self.hints_on and not self.miss_done and not self._hint_done("cancel")
                and not (pred.kind == "hit" and pred.hit_body == self.T)
                and self.flight_t >= getattr(pred, "t_closest", float("inf")))
    
    AUTO_SPEED = 3.0      
    START_SLOW = 1.0     
    END_SLOW = 2.0 

    def _flight_update(self, dt):
        if self.miss_freeze:
            return                                   # time is stopped until the player chooses
        if self._miss_should_freeze():
            self.miss_freeze = self.miss_done = True
            return
        keys = pygame.key.get_pressed()
        boost = 2.0 if (keys[pygame.K_SPACE] or keys[pygame.K_RSHIFT] or keys[pygame.K_LSHIFT]) else 1.0
        if boost > 1.0:
            before = self.ff_used
            self.ff_used += dt
            if before < 1.0 <= self.ff_used:          # the moment they learn it
                self._mark_hint("ff")
                self.ff_learned_now = True

       
        gone = sum(d for a, b, d in self.segments[:self.play_seg]) + self.play_age
        left = sum(d for a, b, d in self.segments[self.play_seg:]) - self.play_age
       
        k = min((gone - self.START_SLOW) / 0.4, (left - self.END_SLOW) / 0.4)
        k = max(0.0, min(1.0, k))
        mult = (1.0 + (self.AUTO_SPEED - 1.0) * k) * boost
        # The breath before impact: the last moments before a hit on the
        # target go into slow motion (update() slows dt via _brace_scale), the
        # camera pushes in, the edges darken and it goes quiet - then BOOM.
        pred = self.flight_pred
        if (not self.braced and pred.kind == "hit" and pred.hit_body == self.T
                and self.play_seg == len(self.segments) - 1
                and self.segments[self.play_seg][2] - self.play_age <= self._brace_lead() * mult):
            self.braced = True
            self.brace_age = 0.0
            self.brace_t0 = self.flight_t
            self.app.sounds.play("whoosh")
            self.cam.punch(0.08)
        self.play_age += dt * mult
        while self.play_seg < len(self.segments):
            a, b, d = self.segments[self.play_seg]
            if self.play_age < d:
                taus, tws = self.seg_tables[self.play_seg]
                self.flight_t = float(np.interp(self.play_age, taus, tws))
                break
            self.play_age -= d
            self.play_seg += 1
        else:
            self.flight_t = self.segments[-1][1]
            self._resolve()
            return
        self.world_t = self.flight_t
        while self.shot_tricks and self.shot_tricks[0].t <= self.flight_t:
            self._pop_trick(self.shot_tricks.pop(0))
        if self.obstacle_events:
            self._obstacle_flight_fx()
        if self.braced and self.eph.alive[self.T]:
            # Slow motion: push in on the shot and the spot where it will strike,
            # tighter and tighter as it closes (single-segment flights too).
            T = self.T
            p = pred.position(self.flight_t) + self.shot_shift(self.flight_t)
            imp = pred.position(pred.t_hit) + self.shot_shift(pred.t_hit)
            P = self.eph.positions(self.flight_t)
            off = self.flight_offsets()
            if off is not None:
                P = P + off
            H = hitbox_radius(self.eph.radius[T], T)
            d = float(np.hypot(*(p - P[T])))
            self.cam.frame([p, imp, P[T]], margin=0.12, min_half=max(0.6 * d, 0.75 * H))
        elif self.play_seg == len(self.segments) - 1 and len(self.segments) > 1 and self.flight_focus >= 0:
            # The encounter: zoom in on the target and the shot.
            pred = self.flight_pred
            p = pred.position(self.flight_t) + self.shot_shift(self.flight_t)
            P = self.eph.positions(self.flight_t)
            off = self.flight_offsets()
            if off is not None:
                P = P + off
            f = self.flight_focus
            self.cam.frame([P[f], p], margin=0.15, min_half=1.6 * hitbox_radius(self.eph.radius[f], f, f == self.T))

    def _pop_trick(self, tr):
        """Call a trick out where it happened: each one in a chain rings a
        note higher and stacks a little higher on screen."""
        ui = self.app.ui
        col = TRICK_COLORS.get(tr.kind, GOLD)
        k = self.trick_chain
        self.trick_chain += 1
        self.trick_points += tr.points
        where = tr.pos.copy()
        label = tr.label if k == 0 else f"{tr.label}  x{k + 1}"
        # Big and dead centre (wherever the camera is), the points where it happened.
        self.callouts.append({"text": label, "pts": tr.points, "col": col, "age": 0.0, "k": k})
        self.callouts = self.callouts[-4:]
        self.fx.append(FloatText(f"+{tr.points}", lambda q=where: q, GOLD, "h2", 1.5, 30 + 26 * k))
        self.fx.append(Shockwave(lambda q=where: q, col, ui.px(80 + 20 * k), 0.55, 3))
        self.app.sounds.play(f"chime{min(k, 11)}")
        self.cam.punch(0.04 + 0.02 * min(k, 4))
        self.cam.shake = max(self.cam.shake, ui.px(2 + min(k, 4)))


    def _can_cancel(self) -> bool:
        if self.paused or self.help_open:
            return False
        if self.state == "aim":
            return self.fire_pending
        if self.state != "flight":
            return False
        if self.is_tutorial or (self.hints_on and not self._hint_done("cancel")):          # в обучении можно всегда
            return True
        total = sum(d for a, b, d in self.segments)
        gone = sum(d for a, b, d in self.segments[:self.play_seg]) + self.play_age
        return gone <= total * CANCEL_WINDOW
    
    def cancel_shot(self):
        """Abort the shot in flight: nothing it would have done happens, and
        you get the shot (and its energy) back."""
        self.miss_freeze = False
        if self.state == "aim" and self.fire_pending:
            self.fire_pending = False
            self.calib = None
            self._toast("Launch cancelled.", 2)
            return
        if self.state != "flight":
            return
        self.shots_left += 1
        self._mark_hint("cancel")
        self.shots_fired -= 1
        self.energy_spent -= getattr(self, "shot_energy", 0.0)
        self.shot_energy = 0.0
        self.flight_tricks, self.shot_tricks = [], []
        self.trick_chain = self.trick_points = 0
        self.callouts = []
        self.braced = False
        self.brace = 0.0
        self.brace_age = 0.0
        self.pull_mask = None
        self.pull_dom = -1
        self.obstacle_events = []
        self._pull_q = 0.0
        self.slowmo = 0.0
        self.fx = [f for f in self.fx if not isinstance(f, FloatText)]
        self.app.sounds.play("thud")
        self._back_to_aim()
        self._toast("Shot cancelled - you have it back.", 2.5)

    def skip_flight(self):
        if self.state == "flight":
            self._mark_hint("skip")
            self.flight_t = self.segments[-1][1]
            self.play_seg = len(self.segments)
            self.world_t = self.flight_t
            self._resolve()
        elif self.state == "knockout":
            self.knock["age"] = self.knock["dur"]

    # ----------------------------------------------------------- outcome

    def _resolve(self):
        """Apply the shot's consequences.

        1. What it struck.  A DEAD-ON hit (the real planet) shatters it if the
           impact energy beats its remaining integrity, otherwise the planet
           swallows the shot (its momentum and mass) and takes damage.  A
           GRAZE (inside the hitbox, but swinging past) gives the planet the
           flyby's gravitational kick; if that does not knock it out of
           orbit, it takes partial damage instead.
        2. The shot's gravity tugged on everything else it passed.
        3. A target that is shattered, knocked out of orbit or flung away
           means you win.
        """
        
        pred, eph, T = self.flight_pred, self.eph, self.T
        hp_before = float(eph.hp[T])
        while self.shot_tricks:                         # anything right at the end (the hit itself)
            self._pop_trick(self.shot_tricks.pop(0))
        if self.braced:                                 # ...and BOOM
            self.app.sounds.play("slam")
            self.flash = max(self.flash, 0.7)
            self.cam.shake = max(self.cam.shake, self.app.ui.px(14))
        self.state = "outcome"
        self.outcome_age = 0.0
        self._follow_prev = None
        self.assists = []
        hit = pred.kind in ("hit", "other")
        if hit and pred.hit_body not in (SUN, EARTH):
            self.hitstop = 0.12                      # freeze on contact (longer if it shatters)
        t_out = pred.t_hit if hit else pred.t_play_end
        self.world_t = t_out
        P, V = eph.state(t_out)
        if self.pull_mask is not None:                 # where the shot's gravity dragged them
            P = P + pred.displacement(t_out) * self.pull_mask[:, None]
        m = pred.params.mass
        kick = pred.kick_at(t_out).copy()              # what it had given them by then
        events: Dict[int, str] = {}
        b = pred.hit_body
        summary: List[Tuple[str, tuple]] = []
        title, title_color = "MISSED", WARN

        # 1. What it struck.
        if pred.kind == "swallowed":
            o = self.eph.obstacles.items[pred.obstacle]
            oname = OBSTACLE_INFO[o.kind][0].title()
            summary.append((f"Swallowed by a {oname}.", BAD))
            summary.append(("Bend round its core - or use its pull to slingshot past.", DIM))
            title = "SWALLOWED"
            where = pred.swallow_pos.copy()
            ui = self.app.ui
            col = OBSTACLE_COLORS[o.kind]
            self.fx.append(Shockwave(lambda q=where: q, col, ui.px(260), 0.9, 4))
            self.fx.append(Shockwave(lambda q=where: q, (255, 255, 255), ui.px(120), 0.45))
            self.effects.append((Explosion(ui, col, "medium", seed=self.shots_fired + 3),
                                 lambda q=where: q))
            self.fx.append(FloatText("SWALLOWED", lambda q=where: q, col, "big", 2.2, 90))
            self.cam.shake = max(self.cam.shake, ui.px(12))
            self.cam.punch(0.15)
            self.flash = max(self.flash, 0.35)
            self.app.sounds.play("boom")
        elif hit and b == SUN:
            summary.append(("Plunged into the Sun.", WARN))
            title = "BURNED UP"
            self.app.sounds.play("thud")
        elif hit and b == EARTH:
            summary.append(("Fell back to Earth: launch faster than the escape speed.", WARN))
            title = "FELL BACK"
            self.app.sounds.play("thud")
        elif hit:
            M, R = eph.mass[b], eph.radius[b]
            U = binding_energy(M, R)
            name = BODIES[b].name
            kick[b] = 0.0
            if pred.zone == "direct":
                # It really struck the planet: shatter it, or it swallows the shot.
                v_shot = V[b] + pred.v_imp_vec
                v_cm = (M * V[b] + m * v_shot) / (M + m)
                if pred.energy >= eph.hp[b] * U:
                    self._destroy(b, t_out, P[b], v_cm, pred.energy - eph.hp[b] * U, M + m)
                    events[b] = "destroyed"
                else:
                    eph.add_mass(b, m, slug_radius(m))
                    status = self._move_body(b, t_out, P, V, v_cm)
                    if status:
                        events[b] = status
                    else:
                        dmg = pred.energy / U
                        eph.hp[b] = max(0.01, eph.hp[b] - dmg)
                        events[b] = "damaged"
                        self._hit_effect(b, big=True, damage=dmg, pos=P[b], vel=v_cm,
                                         toward=-pred.v_imp_vec)
                        summary.append((f"DIRECT HIT on {name} at {fmt_speed(pred.v_imp)}: {self._pct(dmg)} "
                                        f"damage. Integrity now {self._pct(eph.hp[b])}.", WARN))
                        summary.append(("Not enough energy to shatter it: go heavier or faster.", DIM))
                        title = "DIRECT HIT"
            else:
                # Inside the hitbox.  First the flyby's gravity: does it throw the
                # planet out of orbit?  If not, the hit does damage.
                status = self._move_body(b, t_out, P, V, V[b] + pred.flyby_kick)
                if status:
                    events[b] = status
                else:
                    bull = pred.zone == "bullseye"
                    dmg = min(pred.energy / U, 1.0) * pred.graze_factor if not bull else pred.energy / U
                    if dmg >= eph.hp[b] - 1e-9:
                        self._destroy(b, t_out, P[b], V[b], max(0.0, pred.energy - eph.hp[b] * U), M)
                        events[b] = "destroyed"
                    else:
                        eph.hp[b] -= dmg
                        events[b] = "damaged"
                        self._hit_effect(b, big=bull, damage=dmg, pos=P[b], vel=V[b] + pred.flyby_kick,
                                         toward=-pred.v_imp_vec)
                        H = hitbox_radius(R, b, b == T)
                        frac = pred.q / H
                        where = ("in the bullseye" if bull else "at the very edge" if frac > 0.93
                                 else f"{frac:.0%} of the way out from the centre")
                        summary.append((f"HIT {name} {where}: {self._pct(dmg)} damage. "
                                        f"Integrity now {self._pct(eph.hp[b])}.", WARN))
                        summary.append(("Not enough energy: go heavier or faster." if bull else
                                        "Closer to the centre does more damage; the bullseye does full damage.",
                                        DIM))
                        title = "BULLSEYE" if bull else "HIT"

        # 2. The shot's gravity tugged on everything it passed.  Tugs under 1%
        #    of a body's orbital speed are left out (they cannot knock anything
        #    out of orbit, and this way a clean miss leaves the solar system as
        #    it was).
        changed = bool(events)
        for i in range(1, N_BODIES):
            if i == EARTH or i in events or not eph.alive[i]:
                continue
            parent = BODIES[i].parent
            if float(np.hypot(*kick[i])) < 0.01 * float(np.hypot(*(V[i] - V[parent]))):
                continue
            changed = True
            status = self._move_body(i, t_out, P, V, V[i] + kick[i])
            if status:
                events[i] = status

        # 3. What it means.
        win_kind = events.get(T) if events.get(T) in ("destroyed", "knocked", "unbound") else None
        if not win_kind:
            if events.get(T) == "damaged":
                title_color = WARN
            elif not hit and pred.kind == "escaped":
                summary += self._miss_lines(pred)
                summary.append(("Then it left the solar system.", DIM))
            elif not hit or b != T:
                if hit and b not in (SUN, EARTH):
                    summary.insert(0, (f"Your shot hit {BODIES[b].name} on the way.", WARN))
                    title = "WRONG PLANET"
                summary += self._miss_lines(pred)
        if not hit and math.isfinite(pred.t_closest) and eph.alive[T]:
            self.cam.frame([pred.closest_pos, eph.positions(pred.t_closest)[T]], margin=0.25,
                           min_half=2 * hitbox_radius(eph.radius[T], T))
        collateral = [i for i, k in events.items() if i != T and k in ("destroyed", "knocked", "unbound")]
        for i in collateral:
            verb = {"destroyed": "destroyed", "knocked": "knocked out of orbit", "unbound": "flung away"}[events[i]]
            summary.append((f"Collateral: {BODIES[i].name} {verb}!", BAD))
        self.history.append({"n": self.shots_fired, "pred": pred, "lines": summary, "win": bool(win_kind),
                             "t_end": t_out, "t0": pred.params.t0})
        self.hit_target = events.get(T) == "damaged"
        self.weak_hit = self.hit_target and hp_before - eph.hp[T] < MIN_SHOT_DAMAGE

        self._bank_tricks(events.get(T) in ("damaged", "destroyed", "knocked", "unbound"), bool(win_kind))
        if not win_kind:
            # A clean miss is free; a softening-up hit counts half its energy.
            share = HIT_ENERGY_SHARE if self.hit_target else MISS_ENERGY_SHARE
            self.energy_spent -= (1.0 - share) * getattr(self, "shot_energy", 0.0)
        self.outcome_win = bool(win_kind)
        self.world_changed = changed
        self.last_launch = pred.params.t0
        if win_kind:
            self._win(pred, win_kind)
            return
        if collateral and title == "MISSED":
            title, title_color = "WRONG TARGET", BAD
        sub = ""
        if events.get(T) == "damaged":
            sub = f"{BODIES[T].name} integrity {self._pct(eph.hp[T])}"
        elif summary and len(summary[0][0]) < 70:
            sub = summary[0][0]
        near = False
        if title == "MISSED" and eph.alive[T] and math.isfinite(pred.t_closest):
            # How close was it?  Hype the near misses.
            H = hitbox_radius(eph.radius[T], T)
            ratio = pred.closest / H
            sub = f"Missed {BODIES[T].name} by {fmt_dist(pred.closest)}"
            if ratio < 1.4:
                title, title_color, near = "SO CLOSE!", GOLD, True
            elif ratio < 2.5:
                title, title_color, near = "CLOSE!", (255, 190, 90), True
            elif ratio > 150:
                title = "WAY OFF"
            if near:
                where = pred.closest_pos.copy()
                self.fx.append(FloatText(f"{ratio:.1f} hitboxes away", lambda p=where: p, title_color, "h2", 2.6))
        self.banner = Banner(title, sub, title_color)
        if not (hit and b not in (SUN, EARTH)):
            self.app.sounds.play("fail")

    def _bank_tricks(self, target_hit: bool, won: bool):
        """Tricks pay out only on a shot that hits the target.  In endless
        mode they also feed the combo; a miss breaks it."""
        ui, T = self.app.ui, self.T
        pts = sum(tr.points for tr in self.flight_tricks)
        anchor = (lambda: self.eph.positions(self.world_t)[T])
        run = self.endless
        if target_hit:
            if won and self.shots_fired == 1:
                pts += 250
                self.fx.append(FloatText("ONE SHOT!", anchor, TRICK_COLORS["oneshot"], "big", 2.4, 150))
            if pts:
                self.style_total += pts
                self.fx.append(FloatText(f"TRICKS +{pts:,}", anchor, GOLD, "h1", 2.2, 110))
            if run is not None:
                gained = (1 if self.flight_tricks else 0) + (1 if won and self.shots_fired == 1 else 0)
                if gained:
                    run.combo += gained
                    run.best_combo = max(run.best_combo, run.combo)
                    self.combo_kick = 1.0
                    self.fx.append(FloatText(f"COMBO x{run.mult:g}!", anchor, combo_color(run.combo), "big", 2.0, 190))
                    self.app.sounds.play(f"chime{min(11, 4 + run.combo)}")
        else:
            if pts:
                self._toast(f"{len(self.flight_tricks)} trick{'s' if len(self.flight_tricks) != 1 else ''} "
                            f"(+{pts:,}) lost - tricks only count when the shot hits.", 3.5)
            if run is not None and run.combo > 0:
                self.fx.append(FloatText(f"COMBO x{run.mult:g} LOST", anchor, BAD, "h1", 2.2, 120))
                run.combo = 0
                self.combo_kick = 1.0
                self.app.sounds.play("crack")
                self.cam.shake = max(self.cam.shake, ui.px(8))

    def _spawn_gems(self, amount: int, start_world):
        """Shards of the broken planet streak into the score counter."""
        if amount <= 0:
            return
        start = self.cam.to_screen(np.asarray(start_world, dtype=float))
        end = self._score_pos or (self.app.screen.get_width() - self.app.ui.px(90), self.app.ui.px(28))
        n = 24
        self.score_goal += amount
        col = lerp_color(BODIES[self.T].color, GOLD, 0.5)
        for k in range(n):
            def arrive(k=k):
                self.score_shown = min(self.score_goal, self.score_shown + amount / n)
                self.score_kick = 1.0
                self.app.sounds.play(f"tick{min(15, k * 16 // n)}", 0.8)
            self.ui_fx.append(ScoreGem(start, end, col, 0.45 + 0.035 * k, arrive, seed=97 * k + self.shots_fired))

    def _skip_wait(self):
        """Any key / click hurries past a miss: no watching the replay."""
        if self.state == "outcome" and (not self.outcome_win or self.outcome_age > 1.2):
            self.outcome_age = max(self.outcome_age, 3.4)
        elif self.state == "rewind" and self.rewind is not None:
            self.rewind["age"] = self.rewind["dur"]

    def _move_body(self, b: int, t: float, P, V, v_new) -> Optional[str]:
        """Give body b velocity v_new at time t.  Returns "knocked" or
        "unbound" if that throws it out of its orbit (None if the orbit
        merely shifts).  A target knocked out gets the knock-out cinematic."""
        eph = self.eph
        parent = BODIES[b].parent
        r_rel, v_rel = P[b] - P[parent], v_new - V[parent]
        status, a_old, a_new, e_new = eph.orbit_change(b, t, r_rel, v_rel)
        old_rel = eph.orbit_polyline(b, t, 360) if status != "kept" else None
        if status == "unbound" or not eph.set_orbit_from_state(b, t, r_rel, v_rel):
            run = Runaway(eph, b, t, P[b], v_new)
            eph.destroy(b)
            self.runaways.append(run)
            ex = Explosion(self.app.ui, BODIES[b].color, big=False, seed=b + 3)
            self.effects.append((ex, lambda rr=run: rr.r.copy()))
            if b == self.T:
                self._start_knockout(b, "unbound", t, old_rel, a_old, a_new, e_new, run, r_rel, v_rel)
            return "unbound"
        if status == "knocked":
            if b == self.T:
                self._start_knockout(b, "knocked", t, old_rel, a_old, a_new, e_new, None, r_rel, v_rel)
            else:
                ex = Explosion(self.app.ui, BODIES[b].color, big=False, seed=b + 5)
                self.effects.append((ex, lambda bb=b: self.eph.positions(self.world_t)[bb]))
            return "knocked"
        return None

    def _miss_lines(self, pred: Prediction) -> List[Tuple[str, tuple]]:
        """Where the shot went relative to the target: the information you
        need to correct the next one."""
        eph, T = self.eph, self.T
        if not eph.alive[T] or not math.isfinite(pred.t_closest):
            return [("Never came near the target.", DIM)]
        P, V = eph.state(pred.t_closest)
        parent = BODIES[T].parent
        d = pred.closest_pos - P[T]
        dist = float(np.hypot(*d))
        hb = hitbox_radius(eph.radius[T], T)
        rp = P[T] - P[parent]
        vp = V[T] - V[parent]
        radial = float(d @ rp) / float(np.hypot(*rp))
        along = float(d @ vp) / float(np.hypot(*vp))
        if pred.t_closest - pred.params.t0 < 0.01 * max(pred.t_play_end - pred.params.t0, 1.0):
            return [(f"Went the wrong way: it was never closer to {BODIES[T].name} than at launch "
                     f"({fmt_dist(dist)}).", TEXT)]
        lines = [(f"Missed {BODIES[T].name} by {fmt_dist(dist)} ({dist / hb:,.1f} hitboxes),", TEXT),
                 (f"{fmt_dist(abs(radial))} {'outside' if radial > 0 else 'inside'} its orbit, "
                  f"{fmt_dist(abs(along))} {'ahead of' if along > 0 else 'behind'} it,", DIM),
                 (f"{fmt_span(pred.t_closest - pred.params.t0)} after launch.", DIM)]
        if abs(along) >= abs(radial):
            hint = ("You were late (it had already passed): aim further along its arrows, or launch faster."
                    if along < 0 else
                    "You were early (it hadn't arrived yet): aim less far ahead, or launch slower.")
        else:
            hint = ("You passed outside its orbit: aim more toward the Sun." if radial > 0 else
                    "You passed inside its orbit: aim more away from the Sun, or launch faster.")
        lines.append((hint, ACCENT))
        return lines

    def _destroy(self, b, t, pos, v_cm, excess, mass):
        eph = self.eph
        R = eph.radius[b]
        eph.hp[b] = 0.0
        v_spread = math.sqrt(2 * G * mass / R * 0.7 + max(0.0, excess) / mass)
        deb = Debris(eph, b, t, pos, v_cm, v_spread, seed=b + 17 * self.shots_fired)
        self.debris.append(deb)
        if b == self.T:
            self.shatter_debris = deb                  # the camera follows the cloud as it spreads
        self.effects.append((Explosion(self.app.ui, BODIES[b].color, True, seed=b),
                             lambda d=deb: d.centre()))
        self.flash = 1.0
        self.cam.shake = self.app.ui.px(16)
        self.app.sounds.play("boom")
        self.hitstop = 0.22
        self.slowmo = 1.8
        p = np.asarray(pos, dtype=float).copy()
        self.fx.append(Shockwave(lambda q=p: deb.centre(), (255, 240, 210), self.app.ui.px(520), 1.6, 8))
        self.fx.append(FloatText("SHATTERED!", lambda: deb.centre(), GOLD, "big", 2.6, 100))
        eph.destroy(b)

    def _win(self, pred, kind):
        eff = efficiency_points(self.U0, self.energy_spent)
        spare = self.shots_left * SPARE_SHOT_POINTS
        base = level_score(self.U0, self.energy_spent) + spare        # win + efficiency + spare shots
        style = self.style_total
        lv = self.level
        mult, bonus = 1.0, 1.0
        if self.endless is None:
            score = base + style
            new_best = self.app.save.record(lv, score)
            if self.level_index == 0:
                self.app.save.complete_moon_tutorial()
        else:
            # Tricks add on; the combo multiplies; later sectors are worth +15% each.
            mult = self.endless.mult
            bonus = 1.0 + 0.15 * (self.sector.n - 1)
            score = int(round((base + style) * mult * bonus))
            self.endless.won(score)
            new_best = self.app.save.record_endless(self.endless.cleared, self.endless.total)
        deb = getattr(self, "shatter_debris", None)
        self._spawn_gems(score, deb.centre() if deb is not None and kind == "destroyed"
                         else self.eph.positions(self.world_t)[self.T])
        name = BODIES[self.T].name.upper()
        hit = pred.kind == "hit"
        self.result = {"win": True, "score": score, "stars": stars_for(lv, score), "new_best": new_best,
                       "base": base, "style": style, "mult": mult, "bonus": bonus,
                       "eff": eff, "spare": spare, "spare_n": self.shots_left,
                       "mass": pred.params.mass, "speed": pred.params.speed,
                       "v_imp": pred.v_imp if hit else 0.0, "direct": hit and pred.direct,
                       "flight": (pred.t_hit if hit else pred.t_play_end) - pred.params.t0,
                       "shot": self.shots_fired, "kind": kind, "energy": self.energy_spent,
                       "site": "Earth" if pred.params.site is None else "a station"}
        if kind == "destroyed":
            sub = "It shattered." if self.shots_fired == 1 else "The final blow."
            self.banner = Banner(f"{name} DESTROYED!", f"+{score:,} points", GOLD, 3.2)
            self.result["how"] = sub
        else:
            k = self.knock
            self.state = "knockout"
            self.result.update(a_old=k["a_old"], a_new=k["a_new"], e_new=k["e_new"])
            parent = BODIES[k["parent"]].name
            if kind == "unbound":
                title = f"{name} FLUNG OUT OF ORBIT!"
                sub = f"It is escaping {'the Sun' if k['parent'] == SUN else parent} forever"
            else:
                title = f"{name} KNOCKED OUT OF ORBIT!"
                change = k["a_new"] / k["a_old"] - 1
                sub = (f"Orbit {fmt_dist(k['a_old'])} -> {fmt_dist(k['a_new'])} across "
                       f"({change:+.0%})" if abs(change) > 0.2 else
                       f"Orbit stretched into a long ellipse (eccentricity {k['e_new']:.2f})")
            self.result["how"] = sub
            self.banner = Banner(title, sub, GOLD, k["dur"])
            self._frame_knockout(snap=False)
        self.app.sounds.victory()

    def _outcome_update(self, dt):
        self.outcome_age += dt
        rate = 2 * DAY if self.T != MOON else 0.25 * DAY
        ramp = min(1.0, self.outcome_age / 1.5)
        self.world_t += rate * dt * ramp * ramp * (3 - 2 * ramp)
        deb = getattr(self, "shatter_debris", None)
        if self.outcome_win and deb is not None and deb.live.any():
            # Start close on the shards and pull back as the cloud spreads,
            # so you see the planet fly apart instead of a blob.
            pts = deb.r[deb.live]
            c = np.median(pts, axis=0)
            ext = float(np.percentile(np.hypot(*(pts - c).T), 85))
            self._follow(c)
            self.cam.frame([c - ext, c + ext], margin=0.2, min_half=12 * BODIES[self.T].radius)
        elif getattr(self, "hit_target", False) and self.eph.alive[self.T]:
            # Follow the wounded planet and its spray of chunks as they move on.
            H = hitbox_radius(self.eph.radius[self.T], self.T, True)
            c = self.eph.positions(self.world_t)[self.T]
            self._follow(c)
            self.cam.frame([c], min_half=0.5 * H)

        if self.outcome_age > 3.4:
            if not self.outcome_win:
                self.debris = []                         # faded out: a clean sky to aim in
            if self.outcome_win:
                self.state = "result"
                self._layout_overlay()
            elif self.shots_left <= 0:
                self.result = {"win": False}
                if self.endless is not None:
                    self.result["new_best"] = self.app.save.record_endless(self.endless.cleared,
                                                                           self.endless.total)
                self.state = "result"
                self.app.sounds.play("fail")
                self._layout_overlay()
            elif getattr(self, "hit_target", False):
                # You hit it: the solar system carries on from here, with the
                # damage and whatever the hit did to its orbit.  This is the new
                # launch moment (misses from now on rewind to here).
                self.t_min = self.world_t
                self.t_launch = self.world_t
                self._back_to_aim()
                self._toast("Hit! Keep going from here.", 3)
            else:
                # A miss: the solar system goes back to how it was at launch
                # (anything destroyed stays), shown as a quick rewind - so what
                # you learned from this shot applies directly.
                self._restore_world()
                self.state = "rewind"
                self.rewind = {"from": self.world_t, "to": self.last_launch, "age": 0.0, "dur": 0.7}
                self.banner = Banner("REWINDING", "Back to your launch moment - damage stays", DIM, 1.6)
                self.view_overview()

    def _follow(self, point):
        """Carry the camera along with a moving target, so the easing only has
        to handle zoom and framing (otherwise a planet doing 24 km/s at
        2 days a second drags off-screen while the camera chases it)."""
        point = np.asarray(point, dtype=float)
        prev = getattr(self, "_follow_prev", None)
        if prev is not None:
            self.cam.center = self.cam.center + (point - prev)
            self.cam.goal_center = self.cam.goal_center + (point - prev)
        self._follow_prev = point.copy()

    def _restore_world(self):
        """Undo the orbit changes of the last shot (its damage, and anything it
        destroyed, stay)."""
        snap = getattr(self, "eph_before", None)
        if snap is None:
            return
        eph = self.eph
        for name in ("a0", "adot", "e0", "edot", "L0", "Ldot", "w0", "wdot", "t0", "dir", "mass", "radius"):
            getattr(eph, name)[:] = getattr(snap, name)
        eph.version += 1
        # Wreckage made by the shot being undone would rewind into a planet; chunks
        # from earlier hits (before the launch moment) stay.
        self.debris = [d for d in self.debris if d.t_born <= self.last_launch]
        self.runaways = []

    def _back_to_aim(self):
        self.state = "aim"
        self.world_t = self.t_launch
        self.preview_shown = None
        self.preview_job = None
        self._invalidate()
        self.view_overview()

    def _rewind_update(self, dt):
        rw = self.rewind
        rw["age"] = min(rw["dur"], rw["age"] + dt)
        s = rw["age"] / rw["dur"]
        s = s * s * (3 - 2 * s)                      # ease in and out
        self.world_t = rw["from"] + (rw["to"] - rw["from"]) * s
        if rw["age"] >= rw["dur"]:
            self.t_launch = rw["to"]
            self.rewind = None
            self._back_to_aim()

    # ----------------------------------------------------------- overlays
    def open_help(self):
        self.app.show_help()

    # Cancel any unfinished aiming action
        self.sling = None
        self.sling_pos = None


    def close_help(self):
        self.help_open = False



    def open_pause(self):
        if self.state == "result":
            return
        if self.focus is not None:
            self.focus.cancel()
            self.focus = None
            return
        if self.placing:
            self.placing = False
            return
        self.paused = not self.paused
        self._layout_overlay()

    def _layout_overlay(self):
        app, ui = self.app, self.app.ui
        r = app.screen.get_rect()
        btns = []
        if self.paused and self.endless is not None:
            btns = [Button("RESUME", self.open_pause, "primary", hint="Esc"),
                    Button("NEW RUN", lambda: app.play_endless()),
                    Button("CHOOSE TARGET", lambda: app.show_levels()),
                    Button("SOUND: " + ("ON" if app.sounds.enabled else "OFF"), self._toggle_sound),
                    Button("QUIT TO TITLE", lambda: app.show_title(), "ghost")]
        elif self.paused:
            btns = [Button("RESUME", self.open_pause, "primary", hint="Esc"),
                    Button("RESTART LEVEL", lambda: app.play(self.level_index)),
                    Button("CHOOSE TARGET", lambda: app.show_levels()),
                    Button("SOUND: " + ("ON" if app.sounds.enabled else "OFF"), self._toggle_sound),
                    Button("QUIT TO TITLE", lambda: app.show_title(), "ghost")]
        if self.paused:
            w, h = ui.px(320), ui.px(48)
            y = r.centery - (len(btns) * (h + ui.px(10))) // 2 + ui.px(20)
            for b in btns:
                b.rect = pygame.Rect(r.centerx - w // 2, y, w, h)
                y += h + ui.px(10)
        elif self.state == "result" and self.result is not None:
            nxt = self.level_index + 1
            if self.endless is not None:
                if self.result["win"]:
                    btns = [Button("NEXT SECTOR", self._next_sector, "primary", hint="Enter"),
                            Button("END RUN", lambda: app.show_levels(), "ghost", hint="Esc")]
                else:
                    btns = [Button("NEW RUN", lambda: app.play_endless(), "primary", hint="R"),
                            Button("TARGETS", lambda: app.show_levels(), "ghost", hint="Esc")]
            else:
                btns = [Button("RETRY", lambda: app.play(self.level_index), hint="R")]
                if self.result["win"] and nxt < len(LEVELS):
                    btns.append(Button("NEXT TARGET", lambda: app.play(nxt), "primary", hint="Enter"))
                btns.append(Button("TARGETS", lambda: app.show_levels(), "ghost", hint="Esc"))
            w, h = ui.px(170), ui.px(46)
            total = len(btns) * w + (len(btns) - 1) * ui.px(12)
            x = r.centerx - total // 2
            y = r.centery + ui.px(170)
            for b in btns:
                b.rect = pygame.Rect(x, y, w, h)
                x += w + ui.px(12)
        self.overlay_buttons = btns

    def _next_sector(self):
        self.endless.next()
        self.app.play_endless(self.endless)

    def _toggle_sound(self):
        s = self.app.sounds
        s.enabled = not s.enabled
        self.app.save.sound = s.enabled
        self.app.save.save()
        self._layout_overlay()

    def _toast(self, text, secs=3.0):
        self.toast = (text, time.monotonic() + secs)

    # ----------------------------------------------------------- input

    def _commit_focus(self):
        f = self.focus
        self.focus = None
        if f is not None:
            err = f.finish()
            if err:
                self._toast(err, 4)
                self.app.sounds.play("fail")

    def handle(self, ev):
        app = self.app

        if self._weak_open():
            if ev.type in (pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN):
                self.weak_hit = False
            return

        if self.help_open:

            if ev.type == pygame.KEYDOWN:
                if ev.key in (
                    pygame.K_ESCAPE,
                    pygame.K_RETURN,
                    pygame.K_KP_ENTER,
                    pygame.K_SPACE
                 ):
                    self.close_help()

            self.btn_help_close.handle(ev, app)
            return




        if self.overlay_buttons:
            for b in self.overlay_buttons:
                if b.handle(ev, app):
                    return
            if ev.type == pygame.KEYDOWN:
                if self.paused and ev.key == pygame.K_ESCAPE:
                    self.open_pause()
                elif self.state == "result" and self.endless is not None:
                    if ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE) and self.result["win"]:
                        self._next_sector()
                    elif (not self.result["win"]           # R after a cleared sector must not end the run
                          and ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE, pygame.K_r)):
                        app.play_endless()
                    elif ev.key == pygame.K_ESCAPE:
                        app.show_levels()
                elif self.state == "result":
                    if ev.key == pygame.K_r:
                        app.play(self.level_index)
                    elif ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and self.result["win"] \
                            and self.level_index + 1 < len(LEVELS):
                        app.play(self.level_index + 1)
                    elif ev.key == pygame.K_ESCAPE:
                        app.show_levels()
            return
        # A typed-value box being edited gets every key.
        if self.focus is not None and ev.type == pygame.KEYDOWN:
            res = self.focus.key(ev)
            if res == "done":
                self._commit_focus()
            elif res == "cancel":
                self.focus.cancel()
                self.focus = None
            elif res == "next":
                i = self.fields.index(self.focus)
                self._commit_focus()
                if self.state == "aim":
                    self.focus = self.fields[(i + 1) % len(self.fields)]
                    self.focus.begin()
            return
        if self.btn_menu.handle(ev, app) or self.btn_help.handle(ev, app):
            return
        if self._can_cancel() and self.btn_cancel.handle(ev, app):
            return
        if ev.type == pygame.KEYDOWN:
            self._key(ev)
            return
        if self.state == "aim" and self.sling is None and self.mass_slider.handle(ev, app):
            return
        # Clicks on the card don't aim or pan; the wheel over it doesn't zoom.
        pos = getattr(ev, "pos", None) if ev.type != pygame.MOUSEWHEEL else pygame.mouse.get_pos()
        if (ev.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEWHEEL) and pos is not None
            and (self.card.collidepoint(pos)
                or (self.state == "aim" and self.bottom.collidepoint(pos)))):
            return
        if ev.type == pygame.MOUSEBUTTONDOWN and self.state in ("outcome", "rewind"):
            self._skip_wait()
            return
        self._map_mouse(ev)

    def _try_restart(self):
        """R twice within 2 seconds restarts the level (the first press asks)."""
        now = time.monotonic()
        if now - getattr(self, "_restart_asked", -9.0) < 2.0:
            if self.endless is not None:
                self.app.play_endless()          # a fresh run
            else:
                self.app.play(self.level_index)
        else:
            self._restart_asked = now
            self._toast("Press R again to restart the level.", 2)

    def _key(self, ev):
        k = ev.key
        mods = pygame.key.get_mods()
        if self.miss_freeze and self.state == "flight" and k in (
                pygame.K_SPACE, pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_s):
            self.miss_freeze = False                 # carry on watching the shot
            return
        if k == pygame.K_ESCAPE:
            self.open_pause()

        elif k in (pygame.K_h, pygame.K_F1):
            self.open_help()

        elif k in (pygame.K_h, pygame.K_F1):
            self.open_help()

        elif k == pygame.K_r:
            self._try_restart()

        elif k == pygame.K_1:
            self.view_overview()
        elif k == pygame.K_2:
            if self.site is None:
                self.view_body(EARTH, 60 * self.eph.radius[EARTH])
            else:
                self.cam.frame([self.site], min_half=5e9)
        elif k == pygame.K_3 and self.eph.alive[self.T]:
            self.view_body(self.T, 3 * hitbox_radius(self.eph.radius[self.T], self.T))
        elif k in (pygame.K_c, pygame.K_BACKSPACE) and self._can_cancel():
            self.cancel_shot()
        elif self.state in ("flight", "knockout"):
            if k in (pygame.K_s, pygame.K_RETURN, pygame.K_KP_ENTER):
                self.skip_flight()
        elif self.state in ("outcome", "rewind"):
            if k in (pygame.K_SPACE, pygame.K_s, pygame.K_RETURN, pygame.K_KP_ENTER):
                self._skip_wait()
        elif self.state == "aim":
            if k in (pygame.K_SPACE, pygame.K_RETURN, pygame.K_KP_ENTER):
                self.fire()
            elif k == pygame.K_p:
                self.start_placing()
            elif k == pygame.K_e:
                self.use_earth()
            elif k == pygame.K_LEFTBRACKET:
                self._shift_date(-(30 if mods & pygame.KMOD_SHIFT else 1) * DAY)
            elif k == pygame.K_RIGHTBRACKET:
                self._shift_date((30 if mods & pygame.KMOD_SHIFT else 1) * DAY)

    # Slingshot: press anywhere on the map, pull back, let go.  The shot flies
    # the opposite way to the pull; a longer pull means a faster shot.
    SLING_MIN_PX = 14        # shorter pulls cancel

    def _sling_max_px(self) -> float:
        return self.app.ui.px(230)

    def _sling_aim(self, pos):
        """Set direction and speed from the current pull."""
        sx, sy = self.sling
        dx, dy = pos[0] - sx, pos[1] - sy
        d = math.hypot(dx, dy)
        if d < self.SLING_MIN_PX:
            return
        self._set_world_angle(math.atan2(dy, -dx))       # screen y points down
        f = min(d / self._sling_max_px(), 1.0)
        # Half a pull = the level's usual speed; a full pull is 4x that.
        self._set_speed(self.level.speed * 4.0 ** (2 * f - 1))

    def _power(self, speed: float) -> float:
        """0..1: how hard this speed is on the slingshot scale."""
        return min(1.0, max(0.0, (math.log(speed / self.level.speed) / math.log(4.0) + 1) / 2))

    def _map_mouse(self, ev):
        cam = self.cam
        sling = getattr(self, "sling", None)
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and self.state == "aim" \
                and not self.fire_pending and not self.placing:      # placing: the click puts the station down
            if self.is_tutorial and not self.pan_used:
                self._toast("First, right-click and drag to move the map!", 3)
                return
            self.sling = ev.pos
            self.sling_pos = ev.pos
            return
        if sling is not None:
            if ev.type == pygame.MOUSEMOTION:
                self.sling_pos = ev.pos
                self._sling_aim(ev.pos)
            elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
                dx, dy = ev.pos[0] - sling[0], ev.pos[1] - sling[1]
                if math.hypot(dx, dy) >= self.SLING_MIN_PX and self.state == "aim":
                    self._sling_aim(ev.pos)
                    self.fire()
                self.sling = None
                self.sling_pos = None
            return
        if ev.type == pygame.MOUSEWHEEL:
            mx, my = pygame.mouse.get_pos()
            if cam.rect.collidepoint((mx, my)):
                cam.zoom_at(1.18 ** ev.y, mx, my)
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button in (1, 2, 3) and cam.rect.collidepoint(ev.pos):
            self.drag_start = ev.pos
            self.dragging = ev.button != 1
        elif ev.type == pygame.MOUSEMOTION and self.drag_start is not None:
            if not self.dragging:
                dx, dy = ev.pos[0] - self.drag_start[0], ev.pos[1] - self.drag_start[1]
                self.dragging = dx * dx + dy * dy > 25
            if self.dragging:
                cam.pan(*ev.rel)
                self.pan_used = True
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button in (1, 2, 3) and self.drag_start is not None:
            if not self.dragging and ev.button == 1 and self.state == "aim":
                w = cam.to_world(*ev.pos)
                if self.placing:
                    self.place_station(w)
                else:
                    sp = self.site_pos()
                    self._set_world_angle(math.atan2(w[1] - sp[1], w[0] - sp[0]))
            self.drag_start = None
            self.dragging = False

    # ----------------------------------------------------------- update

    def update(self, dt):
        if self._weak_open():
            return
    
        if self.help_open:
            return
        self._juice_update(dt)
        if self.hitstop > 0:                    # freeze-frame: the world holds, the camera still rattles
            self.hitstop -= dt
            self.cam.update_shake(dt)
            self.flash = max(0.0, self.flash - dt * 1.1)
            return
        real_dt = dt
        if self.slowmo > 0:
            self.slowmo -= dt
            # 0.3x, easing back to full speed over the last second (no sudden snap).
            f = min(1.0, max(0.0, self.slowmo) / 1.0)
            dt *= 1.0 - 0.7 * f * f * (3 - 2 * f)
        cam_dt = dt
        if self.state == "flight" and self.braced and not self.paused:
            # Pre-impact slow motion: everything in the world slows down (the
            # shot, sparks, rings, callouts' anchors, pulses); the camera keeps
            # real time so it can push in.
            self.brace_age += real_dt
            self.brace = min(1.0, self.brace + real_dt * 4.0)
            dt *= self._brace_scale()
        self.clock += dt
        for f in self.fx:
            f.update(dt)
        self.fx = [f for f in self.fx if not f.done]
        if self.tutorial is not None:
            self.tutorial.update()
        if self.state != "knockout":
            encounter = (self.state == "flight" and (self.braced or (
                len(getattr(self, "segments", [])) > 1 and self.play_seg == len(self.segments) - 1)))
            goal_rate = 9.0 if encounter else 4.0 if self.state == "flight" else 6.0
        else:
            # Pull back quickly to show the whole scene, then follow gently.
            goal_rate = 7.0 if self.knock["age"] < 1.2 else 3.5
        # Blend the follow speed too, so switching states doesn't jerk the camera.
        rate = getattr(self, "_cam_rate", goal_rate)
        self._cam_rate = rate + (goal_rate - rate) * (1 - math.exp(-4.0 * real_dt))
        if self.state == "flight" and self._pull_q > 0.15:
            self.cam.shake = max(self.cam.shake, self.app.ui.px(4) * self._pull_q)
        self.cam.update(cam_dt, self._cam_rate)
        for ex, _ in self.effects:
            ex.update(dt)
        self.effects = [(e, a) for e, a in self.effects if not e.done]
        self.flash = max(0.0, self.flash - real_dt * 2.2)     # the flash fades in real time
        if self.banner is not None:
            self.banner.age += dt
            if self.banner.done:
                self.banner = None
        if self.paused:
            return
        if self.state == "aim":
            self._aim_update(dt)
        elif self.state == "flight":
            self._flight_update(dt)
        elif self.state == "outcome":
            self._outcome_update(dt)
        elif self.state == "knockout":
            self._knockout_update(dt)
        elif self.state == "rewind":
            self._rewind_update(dt)
        elif self.state == "result":
            if self.knock is not None:
                self.world_t += self.result_rate * dt
                pos, pp = self._knock_positions()
                self.knock["trail"].append(pos - pp)
                if len(self.knock["trail"]) > 900:
                    self.knock["trail"] = self.knock["trail"][::2]
            else:
                self.world_t += 1.5 * DAY * dt if self.T != MOON else 0.2 * DAY * dt
        Debris.advance_all(self.debris, self.world_t)   # may lag a few frames after a huge jump
        for d in self.debris:
            for b, count, where in d.impacts:          # chunks that just crashed into something
                if len(self.effects) < 40:
                    ex = Explosion(self.app.ui, BODIES[b].color, "small", seed=count + 13 * b)
                    off = where - self.eph.positions(self.world_t)[b]      # ride along with the body
                    self.effects.append((ex, lambda bb=b, o=off: self.eph.positions(self.world_t)[bb] + o))
            d.impacts.clear()
        for r in self.runaways:
            r.advance_to(self.world_t)

    def _juice_update(self, dt):
        """Real-time (never frozen) bits: particles, counters, the integrity
        ghost and the combo's pulse."""
        for f in self.ui_fx:
            f.update(dt)
        self.ui_fx = [f for f in self.ui_fx if not f.done]
        for c in self.callouts:
            c["age"] += dt
        self.callouts = [c for c in self.callouts if c["age"] < 1.5]
        self.score_kick = max(0.0, self.score_kick - dt * 4)
        self.combo_kick = max(0.0, self.combo_kick - dt * 2.5)
        if self.state != "flight":
            self.brace = max(0.0, self.brace - dt * 3.0)
        if self.state == "result":
            self.result_age += dt
        if self.score_shown < self.score_goal and not any(isinstance(f, ScoreGem) for f in self.ui_fx):
            self.score_shown = self.score_goal
        # Integrity: chunks break off the bar, a white ghost drains behind it.
        eph, T = self.eph, self.T
        hp = float(eph.hp[T]) if eph.alive[T] else 0.0
        if hp < self.hp_seen - 1e-6:
            bar = self._card_bar
            if bar is not None:
                lost = pygame.Rect(bar.x + int(bar.w * hp), bar.y, max(2, int(bar.w * (self.hp_seen - hp))), bar.h)
                self.ui_fx.append(BarChunks(lost, lerp_color(BAD, GOOD, self.hp_seen), seed=self.shots_fired))
            self.hp_hold = 0.5
        self.hp_seen = hp
        if self.hp_ghost > hp:
            if self.hp_hold > 0:
                self.hp_hold -= dt
            else:
                self.hp_ghost = max(hp, self.hp_ghost - 0.8 * dt)
        else:
            self.hp_ghost = hp
        if self.endless is not None:
            c = self.endless.combo
            vol = 0.0 if c == 0 or self.state == "result" else min(0.55, 0.12 + 0.07 * c)
            self.app.sounds.loop("pulse", vol * (1.0 - 0.85 * self.brace))

    def _aim_update(self, dt):
        if self.focus is None:               # no shortcuts while typing
            keys = pygame.key.get_pressed()
            mods = pygame.key.get_mods()
            shift, ctrl = mods & pygame.KMOD_SHIFT, mods & pygame.KMOD_CTRL
            watched = (pygame.K_LEFT, pygame.K_RIGHT, pygame.K_UP, pygame.K_DOWN,
                       pygame.K_PAGEUP, pygame.K_PAGEDOWN)
            for k in self.keyrep.update(dt, keys, watched):
                if k in (pygame.K_LEFT, pygame.K_RIGHT):
                    step = math.radians(0.001 if (shift and ctrl) else 0.01 if ctrl else 0.1 if shift else 1.0)
                    self._set_angle(self.angle + (step if k == pygame.K_LEFT else -step))
                elif k in (pygame.K_UP, pygame.K_DOWN):
                    f = 1.001 if shift else 1.1 if ctrl else 1.01
                    self._set_speed(self.speed * (f if k == pygame.K_UP else 1 / f))
                elif k in (pygame.K_PAGEUP, pygame.K_PAGEDOWN):
                    f = 1.05 if shift else 2.0
                    self._set_mass(self.mass * (f if k == pygame.K_PAGEUP else 1 / f))
            waiting = keys[pygame.K_w] or self.btn_wait.pressed
        else:
            waiting = self.btn_wait.pressed
        if waiting:
            self.wait_time += dt
            rate = min(400.0, 6.0 * 2 ** (self.wait_time / 0.5)) * DAY
            self._set_date(self.t_launch + rate * dt)
        else:
            self.wait_time = 0.0
        self.world_t = self.t_launch
        self._compute_step()

    # ----------------------------------------------------------- drawing

    def draw(self, surf):
        ui = self.app.ui
        eph = self.eph
        scr = self.app.world.draw(surf, self.cam, eph, self.world_t, target=self.T,
                                  offsets=self.flight_offsets())
        clip = surf.get_clip()
        surf.set_clip(self.cam.rect)
        self._draw_target_damage(surf, scr)
        self._draw_zones(surf)
        self._draw_field_grid(surf)
        self._draw_obstacles(surf)
        self._draw_debris(surf)
        if self.knock is not None:
            self._draw_knock(surf)
        self._draw_runaways(surf)

        if self.state == "aim":
            self._draw_history(surf)
            self._draw_aim_layer(surf, scr)
        elif self.state in ("flight", "outcome"):
            self._draw_flight_layer(surf)

        for ex, anchor in self.effects:
            ex.draw(surf, self.cam.to_screen(anchor()))
        for f in self.fx:
            f.draw(surf, self.cam, ui)
        if self.state == "aim":
            self._draw_sling(surf)
        if self.banner is not None:
            self.banner.draw(surf, ui, (self.cam.rect.centerx, self.cam.rect.y + ui.px(90)))
        surf.set_clip(clip)
        if self.brace > 0.01:
            self._draw_brace(surf)
        self._draw_callouts(surf)
        if self.endless is not None and self.state != "result":
            m = pygame.Rect(0, 0, ui.px(170), ui.px(24))
            m.midtop = (self.cam.rect.centerx, self.cam.rect.y + ui.px(12))
            draw_combo_meter(surf, ui, m, self.endless.combo, self.endless.mult, time.monotonic(), self.combo_kick)
        if self.flash > 0.02:
            ui.veil(surf, (255, 240, 220, 200 * self.flash ** 2))
        self._draw_simple_hud(surf)

        if self.state != "result":
            self._draw_card(surf)

        if self.state == "aim":
            self._draw_bottom_panel(surf)
        if self._can_cancel():
            self.btn_cancel.label = "CANCEL SHOT" if self.state == "flight" else "CANCEL LAUNCH"
            self.btn_cancel.draw(surf, ui)

        text, until = self.toast
        if text and time.monotonic() < until:
            img = ui.text(text, "body", TEXT)
            r = img.get_rect(midbottom=(self.cam.rect.centerx, self.bottom.top - ui.px(16)))
            ui.panel(surf, r.inflate(ui.px(24), ui.px(12)), (20, 24, 44), 235)
            surf.blit(img, r)
        if self.state == "result" and self.result is not None:
            self._draw_result(surf)
        for f in self.ui_fx:
            f.draw(surf, ui)
        if self.miss_freeze and self.state == "flight":
            self._draw_miss_hint(surf)
        else:
            self._draw_ff_hint(surf)
            self._draw_skip_hint(surf)
        self._draw_pan_hint(surf)
        self._draw_mass_hint(surf)
        if self._weak_open():
            self._draw_weak_popup(surf)
        if self.paused:
            self._draw_pause(surf)

        if self.help_open:
            self._draw_help_overlay(surf)

    def _hint_done(self, name) -> bool:
        """On the Moon tutorial a hint is 'done' only in this attempt; later levels use the save."""
        if self.is_tutorial:
            return name in self.hints_done
        return self.app.save.hint_seen(name)

    def _mark_hint(self, name):
        self.hints_done.add(name)
        self.app.save.mark_hint(name)

    def _flight_progress(self) -> float:
        """0 at launch .. 1 at the end of the flight."""
        total = sum(d for a, b, d in self.segments)
        gone = sum(d for a, b, d in self.segments[:self.play_seg]) + self.play_age
        return gone / max(total, 1e-9)

    def _draw_ff_hint(self, surf):
        """Tutorial: point at SPACE on the first shot until the player has used it."""
        if not (self.hints_on and self.state == "flight" and not self.paused
                and not self._hint_done("ff") and self.ff_used < 1.0):
            return
        ui = self.app.ui
        t = time.monotonic()
        cx = self.cam.rect.centerx
        rad = ui.px(10)
        key = pygame.Rect(0, 0, ui.px(260), ui.px(54))
        key.midbottom = (cx, self.bottom.top - ui.px(24))
        pygame.draw.rect(surf, (70, 84, 130), key.move(0, ui.px(6)), border_radius=rad)
        cap = key.move(0, (int(t * 2) % 2) * ui.px(4))       # looks pressed every half second
        pygame.draw.rect(surf, (28, 36, 70), cap, border_radius=rad)
        pygame.draw.rect(surf, GOLD, cap, ui.px(3), border_radius=rad)
        ui.blit(surf, "SPACE", cap.center, "h2", GOLD, True, "center")
        tip = key.top - ui.px(10) + math.sin(t * 5) * ui.px(7)
        pygame.draw.line(surf, GOLD, (cx, tip - ui.px(46)), (cx, tip - ui.px(12)), ui.px(8))
        pygame.draw.polygon(surf, GOLD, [(cx, tip), (cx - ui.px(18), tip - ui.px(20)),
                                         (cx + ui.px(18), tip - ui.px(20))])
        ui.blit(surf, "HOLD TO FAST FORWARD", (cx, tip - ui.px(58)), "h2", GOLD, True, "midbottom")

    def _draw_skip_hint(self, surf):
        """Shown on a later flight, after Fast-forward has been learned (never in the same flight)."""
        if not (self.hints_on and self.state == "flight" and not self.paused and not self.braced
                and self._hint_done("ff") and not self.ff_learned_now
                and not self._hint_done("skip") and self._flight_progress() < 0.5):
            return
        ui = self.app.ui
        t = time.monotonic()
        cx = self.cam.rect.centerx
        rad = ui.px(10)
        key = pygame.Rect(0, 0, ui.px(120), ui.px(54))
        key.midbottom = (cx, self.bottom.top - ui.px(24))
        pygame.draw.rect(surf, (70, 84, 130), key.move(0, ui.px(6)), border_radius=rad)
        cap = key.move(0, (int(t * 2) % 2) * ui.px(4))
        pygame.draw.rect(surf, (28, 36, 70), cap, border_radius=rad)
        pygame.draw.rect(surf, GOLD, cap, ui.px(3), border_radius=rad)
        ui.blit(surf, "S", cap.center, "h2", GOLD, True, "center")
        tip = key.top - ui.px(10) + math.sin(t * 5) * ui.px(7)
        pygame.draw.line(surf, GOLD, (cx, tip - ui.px(46)), (cx, tip - ui.px(12)), ui.px(8))
        pygame.draw.polygon(surf, GOLD, [(cx, tip), (cx - ui.px(18), tip - ui.px(20)),
                                         (cx + ui.px(18), tip - ui.px(20))])
        ui.blit(surf, "PRESS S TO SKIP THE FLIGHT", (cx, tip - ui.px(58)), "h2", GOLD, True, "midbottom")

    def _draw_pan_hint(self, surf):
        """Tutorial: show that right-click + drag moves the map (before the first shot)."""
        if not (self.state == "aim" and self.endless is None and self.level_index == 0
                and self.shots_fired == 0 and not self.pan_used and not self.paused
                and not self.app.save.moon_tutorial_completed):
            return
        ui = self.app.ui
        t = time.monotonic()
        cx, top = self.cam.rect.centerx, self.cam.rect.y + ui.px(110)
        card = pygame.Rect(0, 0, ui.px(520), ui.px(170))
        card.midtop = (cx, top)
        ui.panel(surf, card, (20, 24, 44), 235)
        # The mouse slides side to side, as if dragging.
        mx = cx + math.sin(t * 2.0) * ui.px(36)
        body = pygame.Rect(0, 0, ui.px(46), ui.px(70))
        body.center = (int(mx), card.y + ui.px(58))
        pygame.draw.rect(surf, (28, 36, 70), body, border_radius=ui.px(22))
        glow = 0.5 + 0.5 * math.sin(t * 6.0)
        right = tuple(int(g + (255 - g) * 0.5 * glow) for g in GOLD)
        pygame.draw.rect(surf, right, pygame.Rect(body.centerx, body.top, body.w // 2, ui.px(30)),
                         border_top_right_radius=ui.px(22))
        pygame.draw.rect(surf, GOLD, body, ui.px(3), border_radius=ui.px(22))
        pygame.draw.line(surf, GOLD, (body.centerx, body.top), (body.centerx, body.top + ui.px(30)), ui.px(3))
        pygame.draw.line(surf, GOLD, (body.left, body.top + ui.px(30)), (body.right, body.top + ui.px(30)), ui.px(3))
        for s in (-1, 1):                                      # arrows either side
            x0 = cx + s * ui.px(110)
            pygame.draw.polygon(surf, GOLD, [(x0 + s * ui.px(18), card.y + ui.px(58)),
                                             (x0, card.y + ui.px(40)), (x0, card.y + ui.px(76))])
        ui.blit(surf, "RIGHT-CLICK + DRAG TO MOVE THE MAP", (cx, card.bottom - ui.px(16)),
                "h2", GOLD, True, "midbottom")

    def _draw_mass_hint(self, surf):
        """Point at the mass slider (heavier = harder hit): on the Moon after
        the map step, and on Venus and Mars straight away."""
        moon = self.is_tutorial and self.pan_used
        venus_or_mars = self.endless is None and self.level_index in (1, 2)
        if not (moon or venus_or_mars):
            return
        if not (self.state == "aim" and self.shots_fired == 0
                and not self.mass_used and not self.paused):
            return
        ui = self.app.ui
        t = time.monotonic()
        s = self.mass_slider.rect
        frame = pygame.Rect(s.x - ui.px(16), self.bottom.y + ui.px(6),
                            s.w + ui.px(32), self.bottom.h - ui.px(12))
        pulse = 0.5 + 0.5 * math.sin(t * 6.0)
        col = tuple(int(g + (255 - g) * 0.5 * pulse) for g in GOLD)
        pygame.draw.rect(surf, col, frame, ui.px(4), border_radius=ui.px(10))
        cx = s.centerx
        tip = frame.top - ui.px(12) + math.sin(t * 5) * ui.px(7)
        pygame.draw.line(surf, GOLD, (cx, tip - ui.px(46)), (cx, tip - ui.px(12)), ui.px(8))
        pygame.draw.polygon(surf, GOLD, [(cx, tip), (cx - ui.px(18), tip - ui.px(20)),
                                         (cx + ui.px(18), tip - ui.px(20))])
        ui.blit(surf, "but it scores fewer points", (cx, tip - ui.px(56)), "small", DIM, False, "midbottom")
        ui.blit(surf, "HEAVIER = HITS HARDER", (cx, tip - ui.px(78)), "h2", GOLD, True, "midbottom")
        ui.blit(surf, "TRY THE MASS SLIDER!", (cx, tip - ui.px(112)), "h1", GOLD, True, "midbottom")

    def _draw_miss_hint(self, surf):
        """Tutorial: the shot missed and time is stopped -> point at CANCEL SHOT."""
        ui = self.app.ui
        t = time.monotonic()
        b = self.btn_cancel.rect
        cx = b.centerx
        glow = 0.5 + 0.5 * math.sin(t * 6.0)
        col = tuple(int(g + (255 - g) * 0.5 * glow) for g in GOLD)
        pygame.draw.rect(surf, col, b.inflate(ui.px(18), ui.px(18)), ui.px(4),
                         border_radius=ui.px(10))                       # glowing frame on the button
        tip = b.top - ui.px(14) + math.sin(t * 5) * ui.px(7)
        pygame.draw.line(surf, GOLD, (cx, tip - ui.px(46)), (cx, tip - ui.px(12)), ui.px(8))
        pygame.draw.polygon(surf, GOLD, [(cx, tip), (cx - ui.px(18), tip - ui.px(20)),
                                         (cx + ui.px(18), tip - ui.px(20))])
        ui.blit(surf, "(or press SPACE to keep watching)", (cx, tip - ui.px(56)),
                "small", DIM, False, "midbottom")
        ui.blit(surf, "CANCEL THE SHOT TO GET IT BACK", (cx, tip - ui.px(78)),
                "h2", GOLD, True, "midbottom")
        ui.blit(surf, "YOU MISSED!", (cx, tip - ui.px(112)), "h1", (255, 110, 120), True, "midbottom")

    def _draw_brace(self, surf):
        """The slow-motion look: a vignette closing in on the shot and its
        target (they stay bright, the rest of the sky sinks into shadow) and
        cinema bars sliding in."""
        ui, cam = self.app.ui, self.cam
        if self.state == "flight" and self.eph.alive[self.T]:
            pred, t = self.flight_pred, self.flight_t
            p = cam.to_screen(pred.position(t) + self.shot_shift(t))
            P = self.eph.positions(t)
            off = self.flight_offsets()
            g = cam.to_screen(P[self.T] + (off[self.T] if off is not None else 0.0))
            self._brace_focus = (float(p[0] + g[0]) / 2, float(p[1] + g[1]) / 2)
        e = self.brace * self.brace * (3 - 2 * self.brace)
        draw_vignette(surf, self._brace_focus or cam.rect.center, 0.92 * e)
        bar = int(cam.rect.h * 0.075 * e)
        if bar > 0:
            surf.fill((0, 0, 0), pygame.Rect(cam.rect.x, cam.rect.y, cam.rect.w, bar))
            surf.fill((0, 0, 0), pygame.Rect(cam.rect.x, cam.rect.bottom - bar, cam.rect.w, bar))

    def _draw_impact_mark(self, surf):
        """While bracing: a lock-on reticle on the spot the shot will strike,
        closing in as the shot arrives."""
        pred, ui = self.flight_pred, self.app.ui
        imp = self.cam.to_screen(pred.position(pred.t_hit) + self.shot_shift(pred.t_hit))
        span = max(pred.t_hit - self.brace_t0, 1.0)
        left = min(1.0, max(0.0, (pred.t_hit - self.flight_t) / span))   # 1 at the start .. 0 at impact
        a = min(1.0, self.brace * 1.5)
        col = lerp_color(BG, lerp_color(GOLD, (255, 90, 60), 1 - left), a)
        r = ui.px(14) + int(ui.px(70) * left)
        x, y = int(imp[0]), int(imp[1])
        spin = self.clock * 2.5
        rect = pygame.Rect(x - r, y - r, 2 * r, 2 * r)
        for k in range(4):                                   # four brackets turning in
            a0 = spin + k * math.pi / 2
            pygame.draw.arc(surf, col, rect, a0, a0 + 0.7, max(2, ui.px(2)))
        pygame.draw.circle(surf, col, (x, y), max(2, ui.px(3)))

    def _draw_obstacles(self, surf):
        """Endless mode: dark stars, repulsors, sentinels, twins and mines."""
        fld = getattr(self.eph, "obstacles", None)
        if fld is None or not fld.n:
            return
        ui, cam = self.app.ui, self.cam
        t = self.world_t
        P = self.eph.positions(t)
        O = fld.positions(P, t)
        S = cam.to_screen(O)
        now = time.monotonic()
        view = cam.rect.inflate(ui.px(200), ui.px(200))
        # Paths of the ones that circle: the sentinel's orbit, the twins' dance.
        done = set()
        for i, o in enumerate(fld.items):
            key = (o.cx, o.cy, o.radius)
            if o.radius <= 0 or key in done:
                continue
            done.add(key)
            c = cam.to_screen(self._obstacle_centre(fld, i, P))
            rr = o.radius * cam.scale
            if ui.px(6) < rr < 5000:
                col = lerp_color(BG, OBSTACLE_COLORS[o.kind], 0.35)
                n = max(24, min(160, int(rr / 4)))
                for k in range(0, n, 2):                    # dashed
                    a0, a1 = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
                    pygame.draw.line(surf, col, (c[0] + rr * math.cos(a0), c[1] + rr * math.sin(a0)),
                                     (c[0] + rr * math.cos(a1), c[1] + rr * math.sin(a1)), 1)
        labelled = set()
        for i, o in enumerate(fld.items):
            x, y = float(S[i][0]), float(S[i][1])
            if not view.collidepoint(x, y):
                continue
            col = OBSTACLE_COLORS[o.kind]
            core = max(ui.px(3 if o.kind == "mine" else 5), int(o.core * cam.scale))
            if core > 4000:
                continue
            if o.kind == "repulsor":
                size = max(ui.px(14), min(ui.px(260), int(1.2 * o.soft * cam.scale)))
                for k in range(3):                          # rings pushing outward
                    f = ((now * 0.6 + k / 3.0) % 1.0)
                    pygame.draw.circle(surf, lerp_color(BG, col, 1.0 - f), (x, y), max(2, int(size * f)),
                                       max(1, ui.px(2)))
                blit_glow(surf, (x, y), _qpx(size * 0.5), lerp_color((0, 0, 0), col, 0.5))
                pygame.draw.circle(surf, (235, 250, 255), (x, y), ui.px(4))
            else:
                halo = min(ui.px(260), max(core * 4, ui.px(24)))
                breathe = 0.85 + 0.15 * math.sin(now * 2.4 + i)
                blit_glow(surf, (x, y), _qpx(halo), lerp_color((0, 0, 0), col, 0.7 * breathe))
                pygame.draw.circle(surf, (0, 0, 0), (x, y), core)
                ring = core + max(1, ui.px(2))
                pygame.draw.circle(surf, col, (x, y), ring, max(1, ui.px(2)))
                if o.kind != "mine":                        # accretion swirl
                    spin = now * (2.2 if o.kind != "sentinel" else 3.0)
                    rect = pygame.Rect(0, 0, 2 * ring + ui.px(8), 2 * ring + ui.px(8))
                    rect.center = (int(x), int(y))
                    for k in range(2):
                        a = spin + k * math.pi
                        pygame.draw.arc(surf, lerp_color(col, (255, 255, 255), 0.4), rect, a, a + 1.2,
                                        max(1, ui.px(2)))
                else:
                    pulse = 0.5 + 0.5 * math.sin(now * 5 + i)
                    pygame.draw.circle(surf, lerp_color(col, (255, 255, 255), pulse * 0.5), (x, y),
                                       max(1, core // 2))
            # Name each one while aiming (a twin pair or a mine field once).
            tag = o.kind if o.kind in ("twin", "mine") else i
            if self.state == "aim" and tag not in labelled:
                labelled.add(tag)
                ui.blit(surf, OBSTACLE_INFO[o.kind][0], (x, y + core + ui.px(8)), "tiny", col, True, "midtop")

    def _draw_field_grid(self, surf):
        """Endless mode: a faint grid of space, dented by each obstacle in
        proportion to its real strength.  The dent's size is GM / v^2 - the
        length scale over which it bends a shot arriving at speed v - so a
        dark star dimples it deeply, a mine barely, and a repulsor bulges
        it outward."""
        fld = getattr(self.eph, "obstacles", None)
        if fld is None or not fld.n:
            return
        ui, cam = self.app.ui, self.cam
        v_ref, H = self._obstacle_ref()
        if H * cam.scale < ui.px(8):
            return                                             # too far out to see the dents
        t = self.world_t
        O = fld.positions(self.eph.positions(t), t)           # (n, 2)
        # World spacing: H times a power of two, about 40 px on screen.
        sp = H * 2.0 ** round(math.log2(ui.px(40) / (H * cam.scale)))
        rect = cam.rect
        w0 = cam.to_world(rect.left, rect.bottom)
        w1 = cam.to_world(rect.right, rect.top)
        gx = np.arange(math.floor(w0[0] / sp), math.ceil(w1[0] / sp) + 1) * sp
        gy = np.arange(math.floor(w0[1] / sp), math.ceil(w1[1] / sp) + 1) * sp
        if len(gx) * len(gy) > 9000:
            return
        fine = sp / 5.0
        L = fld.gm / (v_ref * v_ref)                          # signed dent sizes [m]
        cap = 0.55 * H                                        # deepest dent drawn (keeps lines from crossing)
        smooth = 0.6 * H

        def bend(W):
            disp = np.zeros_like(W)
            for i in range(fld.n):
                rv = W - O[i]
                r = np.hypot(rv[..., 0], rv[..., 1])[..., None]
                m = L[i] * H / (r + H) * (r * r / (r * r + smooth * smooth))
                disp -= rv / np.maximum(r, 1.0) * m           # in toward a pull, out from a push
            n = np.hypot(disp[..., 0], disp[..., 1])[..., None]
            return W + disp * (cap * np.tanh(n / cap) / np.maximum(n, 1e-9))   # soft cap

        reach = 4.0 * H                                      # only the patch of space they warp

        def near(W):
            dd = W[:, None, :] - O[None, :, :]
            return (np.einsum("knj,knj->kn", dd, dd) < reach * reach).any(axis=1)

        col = lerp_color(BG, (120, 130, 215), 0.38)
        xs = np.arange(w0[0], w1[0] + fine, fine)
        ys = np.arange(w0[1], w1[1] + fine, fine)
        lines = [np.stack([xs, np.full_like(xs, y)], axis=1) for y in gy]
        lines += [np.stack([np.full_like(ys, x), ys], axis=1) for x in gx]
        for W in lines:
            keep = near(W)
            if not keep.any():
                continue
            S = cam.to_screen(bend(W))
            # Draw each stretch that lies inside the warped patch.
            edges = np.flatnonzero(np.diff(np.concatenate([[0], keep.astype(int), [0]])))
            for a, b in zip(edges[::2], edges[1::2]):
                if b - a >= 2:
                    pygame.draw.aalines(surf, col, False, S[a:b].tolist())

    def _draw_obstacle_pull(self, surf, shot, t):
        """While an obstacle grips the shot: a tether of light from the shot
        to it, as bright as the pull (the real acceleration), sparks flowing
        along it the way the force points, and an arrow showing the net push."""
        fld = getattr(self.eph, "obstacles", None)
        self._pull_q = 0.0
        if fld is None or not fld.n:
            return
        ui, cam = self.app.ui, self.cam
        v_ref, H = self._obstacle_ref()
        O = fld.positions(self.eph.positions(t), t)
        d = O - shot[None]
        r2 = np.einsum("nj,nj->n", d, d) + fld.soft2
        a = fld.gm / (r2 * np.sqrt(r2))                       # signed, per unit of d
        acc = (a[:, None] * d).sum(axis=0)                    # net push of all obstacles [m/s^2]
        q = np.abs(fld.gm) / r2 * H / (v_ref * v_ref)
        s = np.clip(q / 0.6, 0.0, 1.0)
        S = cam.to_screen(O)
        p = cam.to_screen(shot)
        for i in np.flatnonzero(s > 0.04):
            col = OBSTACLE_COLORS[fld.items[i].kind]
            c = lerp_color(BG, col, 0.25 + 0.75 * float(s[i]))
            pygame.draw.line(surf, c, p, S[i], max(1, int(ui.px(1) + ui.px(3) * s[i])))
            blit_glow(surf, (float(S[i][0]), float(S[i][1])), _qpx(ui.px(18) + ui.px(70) * s[i]),
                      lerp_color((0, 0, 0), col, 0.6 * float(s[i])))
            # Sparks run toward a dark star, away from a repulsor.
            dirn = 1.0 if fld.gm[i] > 0 else -1.0
            for k in range(4):
                f = (dirn * self.clock * 1.6 + k / 4.0) % 1.0
                x = p[0] + (S[i][0] - p[0]) * f
                y = p[1] + (S[i][1] - p[1]) * f
                pygame.draw.circle(surf, lerp_color(col, (255, 255, 255), 0.5), (x, y), max(1, ui.px(2)))
        self._pull_q = float(s.max())
        an = float(np.hypot(*acc))
        if self._pull_q > 0.1 and an > 0:
            u = np.array([acc[0], -acc[1]]) / an                 # screen y is down
            ln = ui.px(18) + ui.px(46) * self._pull_q
            tip = p + u * ln
            col = (255, 235, 200)
            pygame.draw.line(surf, col, p, tip, max(2, ui.px(2)))
            side = np.array([-u[1], u[0]])
            hd = ui.px(7)
            pygame.draw.polygon(surf, col, [tip, tip - u * hd * 1.6 + side * hd, tip - u * hd * 1.6 - side * hd])

    @staticmethod
    def _obstacle_centre(fld, i, P):
        """World position of the point obstacle i circles."""
        o = fld.items[i]
        rel = P[fld.target] - P[fld.parent]
        n = math.hypot(float(rel[0]), float(rel[1])) or 1.0
        ux, uy = rel[0] / n, rel[1] / n
        return P[fld.target] + np.array([o.cx * ux - o.cy * uy, o.cx * uy + o.cy * ux])

    def _draw_simple_hud(self, surf):
        """Pause and help icons top-left."""
        ui = self.app.ui
        b = self.btn_menu
        b.draw(surf, ui)
        bw, bh = ui.px(5), ui.px(16)
        for dx in (-ui.px(5), ui.px(5)):
            pygame.draw.rect(surf, TEXT, pygame.Rect(b.rect.centerx + dx - bw // 2,
                                                     b.rect.centery - bh // 2, bw, bh), border_radius=ui.px(1))
        self.btn_help.draw(surf, ui)

    def _draw_card(self, surf):
        """The compact panel: target + integrity, shots left, your shot's speed
        and mass, and what happened last time."""
        ui, eph, T = self.app.ui, self.eph, self.T
        card = self.card
        x, right = card.x + ui.px(14), card.right - ui.px(14)
        # Work out the height first (the last-shot text decides it).
        if self.state == "aim" and self.history:
            lines = [(l, c) for text, c in self.history[-1]["lines"][:4]
                     for l in ui.wrap(text, "small", right - x)[:2]][:5]
        
        elif self.state == "aim" and self.sector is not None:
            lines = [("OBSTACLES  (they bend only your shot)", GOLD)]
            for kind in self.sector.kinds():
                lines.append((f"{OBSTACLE_INFO[kind][0]}: {OBSTACLE_SHORT[kind]}", OBSTACLE_COLORS[kind]))
        elif self.state == "flight":
            lines = [("Hold Space to speed up, S to skip, C to cancel.", FAINT)]
            if self.trick_chain:
                lines.insert(0, (f"{self.trick_chain} trick{'s' if self.trick_chain != 1 else ''}:  "
                                 f"+{self.trick_points:,}  (scores if it hits)", GOLD))
        else:
            lines = []
        show_score = self.endless is not None or self.score_goal > 0
        y_text = card.y + ui.px(78) + (ui.px(26) if show_score else 0)
        card.h = (y_text - card.y) + len(lines) * ui.px(17) + ui.px(10)
        ui.panel(surf, card, PANEL, 225)
        # Target and shots left.
        b = BODIES[T]
        y = card.y + ui.px(12)
        ir = ui.px(13)                                    # icon radius: bigger than the old dot
        ic = (x + ir, y + ui.px(11))
        sprite = self.app.world._sprite(T, ir)            # the same PNG used on the map
        if sprite is not None:
            if not self.app.world._spin_frames(b.name.lower()):      # no spin sheet: turn it slowly
                period = SPIN_SECONDS.get(T, 30.0)
                angle = (time.monotonic() / abs(period) * 360.0) % 360.0
                sprite = pygame.transform.rotozoom(sprite, angle if period < 0 else -angle, 1.0)
            surf.blit(sprite, sprite.get_rect(center=ic))
        else:                                             # no PNG: old dot
            pygame.draw.circle(surf, b.color, ic, ui.px(7))
        ui.blit(surf, b.name, (x + 2 * ir + ui.px(8), y), "h2", TEXT, True)
        for k in range(SHOTS_PER_LEVEL):
            filled = k < self.shots_left
            c = (right - ui.px(6) - k * ui.px(16), y + ui.px(11))
            pygame.draw.circle(surf, ACCENT if filled else (50, 58, 90), c, ui.px(5), 0 if filled else 2)
        y += ui.px(32)
        hp = eph.hp[T] if eph.alive[T] else 0.0
        bar = pygame.Rect(x, y + ui.px(4), right - x - ui.px(44), ui.px(8))
        self._card_bar = bar
        pygame.draw.rect(surf, (36, 44, 74), bar, border_radius=ui.px(4))
        if self.hp_ghost > hp + 1e-4:
            ghost = bar.copy()
            ghost.w = max(1, int(bar.w * self.hp_ghost))
            pygame.draw.rect(surf, (240, 236, 230), ghost, border_radius=ui.px(4))
        fill = bar.copy()
        fill.w = max(1, int(bar.w * hp))
        pygame.draw.rect(surf, lerp_color(BAD, GOOD, hp), fill, border_radius=ui.px(4))
        ui.blit(surf, self._pct(hp), (right, y), "small", TEXT, True, "topright")
        if show_score:
            # The live score: gems fly into it, it bumps as each one lands.
            y += ui.px(26)
            if self.sector is not None:
                ui.blit(surf, f"SECTOR {self.sector.n}", (x, y + ui.px(2)), "small", DIM, True)
            label = "run " if self.endless is not None else "score "
            img = ui.text(f"{label}{self.score_shown:,.0f}", "h2", GOLD, True)
            if self.score_kick > 0.05:
                k = 1 + 0.3 * self.score_kick
                img = pygame.transform.smoothscale(img, (int(img.get_width() * k), int(img.get_height() * k)))
            rect = img.get_rect(midright=(right, y + ui.px(10)))
            if self.score_kick > 0.05:
                blit_glow(surf, rect.center, ui.px(40), lerp_color((0, 0, 0), GOLD, 0.4 * self.score_kick))
            surf.blit(img, rect)
            self._score_pos = rect.center
        else:
            # Not shown yet (no points so far): where it will appear, so the
            # first win's score gems fly into the counter, not a corner.
            self._score_pos = (right - ui.px(50), y + ui.px(26 + 10))

        # Your shot.
       
        # Last shot / hint.
        y = y_text - ui.px(8)
        if lines:
            pygame.draw.line(surf, (40, 48, 80), (x, y), (right, y))
        y = y_text
        for text, col in lines:
            ui.blit(surf, text, (x, y), "small", col)
            y += ui.px(17)



    def _draw_bottom_panel(self, surf):
        """Bottom panel: mass slider on the left, how to shoot on the right."""
        ui = self.app.ui
        b = self.bottom
        ui.panel(surf, b, PANEL, 225)
        s = self.mass_slider.rect

        # Left: mass
        ui.blit(surf, "SET MASS", (s.x, b.y + ui.px(14)), "h2", GOLD, True)
        ui.blit(surf, fmt_mass(self.mass, 3), (s.right, b.y + ui.px(16)),
                "body", TEXT, True, "topright")
        self.mass_slider.draw(surf, ui)
        ui.blit(surf, "LIGHT", (s.x, s.bottom + ui.px(10)), "small", DIM)
        ui.blit(surf, "HEAVY", (s.right, s.bottom + ui.px(10)), "small", DIM, anchor="topright")

        # Divider
        div_x = s.right + ui.px(28)
        pygame.draw.line(surf, (40, 48, 80), (div_x, b.y + ui.px(14)), (div_x, b.bottom - ui.px(14)))

        # Right: how to shoot (the text changes while you are pulling)
        cx = (div_x + b.right) // 2
        if self.sling is not None:
            ui.blit(surf, "RELEASE TO SHOOT!", (cx, b.y + ui.px(12)), "h1", GOOD, True, "midtop")
            ui.blit(surf, "Speed: " + fmt_speed(self.speed, 3), (cx, b.y + ui.px(48)),
                    "h2", TEXT, True, "midtop")
        else:
            ui.blit(surf, "DRAG BACK ANYWHERE!", (cx, b.y + ui.px(12)), "h1", TEXT, True, "midtop")
            ui.blit(surf, "LET GO TO SHOOT", (cx, b.y + ui.px(48)), "h1", GOLD, True, "midtop")
        ui.blit(surf, "Longer pull = faster shot.  Heavy hits harder, but scores less.",
                (cx, b.bottom - ui.px(26)), "small", DIM, anchor="midtop")
       

    def _draw_sling(self, surf):
        """The rubber band from the launch site while you pull, or a small
        pulsing ring on the launch site so you know where shots come from."""
        ui = self.app.ui
        e = self.cam.to_screen(self.site_pos())
        ex, ey = int(e[0]), int(e[1])
        if self.sling is None or self.sling_pos is None:
            pulse = 0.5 + 0.5 * math.sin(time.monotonic() * 3)
            pygame.draw.circle(surf, lerp_color(BG, ACCENT, 0.4 + 0.5 * pulse), (ex, ey),
                               ui.px(14 + 4 * pulse), ui.px(2))
            return
        dx = self.sling_pos[0] - self.sling[0]
        dy = self.sling_pos[1] - self.sling[1]
        d = math.hypot(dx, dy)
        if d < self.SLING_MIN_PX:
            return
        mx = self._sling_max_px()
        if d > mx:
            dx, dy, d = dx * mx / d, dy * mx / d, mx
        f = d / mx
        col = lerp_color(lerp_color(GOOD, GOLD, min(1.0, f * 2)), BAD, max(0.0, f * 2 - 1))
        # Near full power the stone strains and shakes.
        jit = ui.px(3) * max(0.0, (f - 0.85) / 0.15)
        t = time.monotonic()
        back = (ex + dx + jit * math.sin(t * 61), ey + dy + jit * math.cos(t * 47))
        thick = ui.px(2 + 4 * f)
        # Glow under the band that gets hotter as you pull.
        blit_glow(surf, back, ui.px(18 + 26 * f), tuple(int(c * (0.3 + 0.5 * f)) for c in col))
        blit_glow(surf, (ex, ey), ui.px(14 + 30 * f), tuple(int(c * 0.5 * f) for c in col))
        # Two strands to the stone (a slingshot, not a stick).
        ux, uy = -dx / d, -dy / d
        px_, py_ = -uy * ui.px(8), ux * ui.px(8)
        for s in (1, -1):
            pygame.draw.line(surf, col, (int(ex + s * px_), int(ey + s * py_)), (int(back[0]), int(back[1])), thick)
        pygame.draw.circle(surf, col, (int(back[0]), int(back[1])), ui.px(9 + 3 * f))
        pygame.draw.circle(surf, (255, 255, 255), (int(back[0]), int(back[1])), ui.px(5 + 2 * f))
        # Arrow ahead: longer with power.
        L = ui.px(30) + d * 0.6
        tip = (ex + ux * L, ey + uy * L)
        for i in range(0, 10, 2):                          # dashed
            a0, a1 = i / 10, (i + 1) / 10
            pygame.draw.line(surf, col, (int(ex + ux * L * a0), int(ey + uy * L * a0)),
                             (int(ex + ux * L * a1), int(ey + uy * L * a1)), ui.px(3))
        k = ui.px(14)
        pygame.draw.polygon(surf, col, [(tip[0], tip[1]),
                                        (tip[0] - k * ux + 0.6 * k * -uy, tip[1] - k * uy + 0.6 * k * ux),
                                        (tip[0] - k * ux - 0.6 * k * -uy, tip[1] - k * uy - 0.6 * k * ux)])
        # Power meter: a small arc around the launch site.
        r = ui.px(26)
        rect = pygame.Rect(ex - r, ey - r, 2 * r, 2 * r)
        pygame.draw.arc(surf, (50, 58, 90), rect, math.pi / 2, math.pi / 2 + 2 * math.pi * 0.999, ui.px(3))
        if f > 0.01:
            pygame.draw.arc(surf, col, rect, math.pi / 2, math.pi / 2 + 2 * math.pi * f, ui.px(4))


        

    def _draw_target_damage(self, surf, scr):
        """Cracks and scorch on a wounded target."""
        eph, T = self.eph, self.T
        if not eph.alive[T] or eph.hp[T] >= 0.999:
            return
        r = body_px(self.app.ui, T, eph.radius[T], self.cam.scale)
        if 5 <= r <= 700:
            draw_damage(surf, self.app.ui, scr[T], r, 1.0 - eph.hp[T], seed=T * 13 + 5,
                        toward=self.dmg_dir.get(T, (0.0, 1.0)))

    def _circle(self, surf, center_world, radius_m, color, width=1):
        c = self.cam.to_screen(center_world)
        r = radius_m * self.cam.scale
        w, h = surf.get_size()
        if 3 <= r < 6 * max(w, h) and abs(c[0] - w / 2) < w + r and abs(c[1] - h / 2) < h + r:
            pygame.draw.circle(surf, color, (int(c[0]), int(c[1])), int(r), width)

    def _draw_zones(self, surf):
        """The target's hitbox (with its bullseye) and integrity, and (with a
        station) the no-launch zone."""
        eph, T, ui = self.eph, self.T, self.app.ui
        if eph.alive[T] and self.state != "knockout":
            P = eph.positions(self.world_t)
            off = self.flight_offsets()
            if off is not None:
                P = P + off
            R = eph.radius[T]
            H = hitbox_radius(R, T)
            self._circle(surf, P[T], H, lerp_color(BG, BAD, 0.8), 2)
            self._circle(surf, P[T], BULLSEYE * H, lerp_color(BG, BAD, 0.55), 1)
            c = self.cam.to_screen(P[T])
            rr = H * self.cam.scale
            if 30 < rr < 3000 and self.state == "aim":
                ui.blit(surf, "HITBOX", (c[0], c[1] - rr - ui.px(4)), "tiny", lerp_color(BG, BAD, 0.8), True,
                        "midbottom")
            if self.state == "aim" and (self.placing or self.site is not None):
                self._circle(surf, P[T], no_launch_radius(R, T), lerp_color(BG, BAD, 0.45))
            if eph.hp[T] < 0.999:
                rr2 = max(body_px(ui, T, R, self.cam.scale), min(rr, ui.px(60)))
                if rr2 < 2000:
                    bw, bh = ui.px(64), ui.px(6)
                    bar = pygame.Rect(int(c[0] - bw / 2), int(c[1] - rr2 - ui.px(16)), bw, bh)
                    pygame.draw.rect(surf, (40, 30, 40), bar, border_radius=ui.px(3))
                    if self.hp_ghost > eph.hp[T] + 1e-4:
                        ghost = bar.copy()
                        ghost.w = max(1, int(bw * self.hp_ghost))
                        pygame.draw.rect(surf, (240, 236, 230), ghost, border_radius=ui.px(3))
                    fill = bar.copy()
                    fill.w = max(1, int(bw * eph.hp[T]))
                    pygame.draw.rect(surf, lerp_color(BAD, GOOD, eph.hp[T]), fill, border_radius=ui.px(3))
        if self.site is not None and self.state not in ("result", "knockout"):
            s = self.cam.to_screen(self.site)
            x, y, k = int(s[0]), int(s[1]), ui.px(6)
            ok = self.station_problem(self.site, self.t_launch if self.state == "aim" else None) is None
            col = ACCENT if ok else BAD
            pygame.draw.polygon(surf, col, [(x, y - k), (x + k, y), (x, y + k), (x - k, y)], 2)
            ui.blit(surf, "STATION", (x + k + ui.px(4), y - ui.px(8)), "tiny", col, True)

    def _draw_path(self, surf, pred: Prediction, upto: Optional[float] = None, dim: float = 0.0,
                   fade_from: Optional[float] = None, color_a=TRAJ_A, color_b=TRAJ_B, width: int = 2,
                   shift_body: int = -1):
        ts, rs, vs = pred.path()
        if len(ts) < 2:
            return
        if shift_body >= 0 and len(pred.flight.path_dr) == len(ts):
            # The path as seen with the pulled body: shift by its displacement.
            rs = rs + np.array(pred.flight.path_dr)[:, shift_body]
        if upto is not None:
            k = int(np.searchsorted(ts, upto))
            ts, rs = ts[:k], rs[:k]
            if len(ts) < 1:
                return
            ts = np.append(ts, upto)
            end = pred.position(upto)
            if shift_body >= 0:
                end = end + pred.displacement(upto)[shift_body]
            rs = np.vstack([rs, end])
        pts = self.cam.to_screen(rs)
        n = len(pts)
        chunk = max(2, n // 32)
        span = max(ts[-1] - ts[0], 1.0)
        for i in range(0, n - 1, chunk - 1):
            seg = pts[i:i + chunk]
            f = (ts[min(i, n - 1)] - ts[0]) / span
            col = lerp_color(color_a, color_b, f)
            a = 1.0 - dim
            if fade_from is not None and ts[min(i, n - 1)] > fade_from:
                a *= max(0.0, 1.0 - (ts[min(i, n - 1)] - fade_from) / max(ts[-1] - fade_from, 1.0))
            draw_polyline(surf, seg, lerp_color(BG, col, a), width if a > 0.6 else 1)

    def _draw_aim_layer(self, surf, scr):
        ui, eph = self.app.ui, self.eph
        # How long the shot will likely take, judged from the tracking line.
        span = 60 * DAY
        pv = self.preview_shown
        if pv is not None and len(pv.path()[0]) > 1:
            ts = pv.path()[0]
            span = max(span, (ts[-1] - ts[0]) / PREVIEW_FRACTION * 1.5)
        span = min(span, self.level.horizon)
        step = self._tick_step(span)
        self.aim_tick_step = step
        # Where the target is going (arrows), with the same time marks as your shot.
        if eph.alive[self.T]:
            self._draw_track(surf, self.T, self.t_launch, self.t_launch + span, self.t_launch, step,
                             lerp_color(BG, BODIES[self.T].color, 0.95))
        self._draw_preview(surf)
        # Aim arrow from the launch site.
        e = self.cam.to_screen(self.site_pos())
        a = self.angle + prograde_angle(eph, self.t_launch, self.site)
        L = ui.px(46)
        tip = (e[0] + L * math.cos(a), e[1] - L * math.sin(a))
        pygame.draw.line(surf, ACCENT, (int(e[0]), int(e[1])), (int(tip[0]), int(tip[1])), ui.px(2))
        for da in (2.6, -2.6):
            q = (tip[0] + ui.px(9) * math.cos(a + da), tip[1] - ui.px(9) * math.sin(a + da))
            pygame.draw.line(surf, ACCENT, (int(tip[0]), int(tip[1])), (int(q[0]), int(q[1])), ui.px(2))
        if self.placing:
            mx, my = pygame.mouse.get_pos()
            if self.cam.rect.collidepoint((mx, my)):
                w = self.cam.to_world(mx, my)
                why = self.station_problem(w)
                col = BAD if why else ACCENT
                k = ui.px(7)
                pygame.draw.polygon(surf, col, [(mx, my - k), (mx + k, my), (mx, my + k), (mx - k, my)], 1)
                ui.blit(surf, why or f"{fmt_dist(float(np.hypot(*w)))} from the Sun",
                        (mx + ui.px(12), my + ui.px(8)), "small", col)

    def _draw_history(self, surf):
        """Earlier shots, drawn in full.  Every shot starts from the same
        moment, so they line up: for a miss, a dashed link shows where the
        target was when your shot passed closest."""
        ui, eph = self.app.ui, self.eph
        shown = [h for h in self.history if h["t0"] >= self.t_min]   # not before a hit moved time on
        for age, h in enumerate(reversed(shown)):
            pred = h["pred"]
            latest = age == 0
            self._draw_path(surf, pred, upto=h["t_end"], dim=0.35 if latest else min(0.85, 0.55 + 0.1 * age),
                            color_a=(150, 160, 190), color_b=(200, 150, 190), width=2 if latest else 1)
            col = (210, 200, 230)
            p = self.cam.to_screen(pred.position(h["t_end"]))
            if pred.kind != "hit" and math.isfinite(pred.t_closest) and eph.alive[self.T]:
                p = self.cam.to_screen(pred.closest_pos)
                g = self.cam.to_screen(eph.positions(pred.t_closest)[self.T])
                pts = np.linspace(p, g, 24)
                for i in range(0, 23, 2):
                    draw_polyline(surf, pts[i:i + 2], lerp_color(BG, col, 0.7), 1)
                R = eph.radius[self.T]
                gr = int(max(body_px(ui, self.T, R, self.cam.scale), ui.px(5)))
                pygame.draw.circle(surf, lerp_color(BG, BODIES[self.T].color, 0.8), (int(g[0]), int(g[1])), gr, 1)
                ui.blit(surf, f"{BODIES[self.T].name} then", (g[0] + gr + ui.px(4), g[1] - ui.px(6)), "tiny",
                        lerp_color(BG, BODIES[self.T].color, 0.8))
            pygame.draw.circle(surf, col, (int(p[0]), int(p[1])), ui.px(3))
            ui.blit(surf, str(h["n"]), (p[0] + ui.px(5), p[1] - ui.px(16)), "small", col, True)

    def _draw_flight_layer(self, surf):
        ui, eph = self.app.ui, self.eph
        pred = self.flight_pred
        t = self.flight_t if self.state == "flight" else min(self.world_t, pred.t_play_end)
        tt = min(t, pred.t_play_end)
        # The target: where it has been (solid) and where it is going (arrows).
        if eph.alive[self.T] and self.state == "flight":
            col = lerp_color(BG, BODIES[self.T].color, 0.9)
            step = self._tick_step(self.flight_t1 - self.flight_t0)
            self._draw_track(surf, self.T, self.flight_t0, tt, self.flight_t0, step,
                             lerp_color(BG, col, 0.5), arrows=False, labels=False, solid=True)
            self._draw_track(surf, self.T, tt, self.flight_t1, self.flight_t0, step, col)
        self._draw_path(surf, pred, upto=tt, shift_body=self.pull_dom)
        if self.state == "flight":
            self._draw_hot_cold(surf, pred, tt)
            if self.braced:
                self._draw_impact_mark(surf)
        if self.state == "flight" or pred.kind not in ("hit", "other"):
            # The shot: a comet whose tail is its last stretch of flight and
            # whose colour heats up with speed.
            span = 0.03 * max(self.flight_t1 - self.flight_t0, 1.0)
            back = np.maximum(tt - np.linspace(0.0, span, 16), pred.params.t0)
            world = np.array([pred.position(float(u)) + self.shot_shift(float(u)) for u in back])
            pts = self.cam.to_screen(world)
            ts_, _, vs_ = pred.path()
            i = min(len(ts_) - 1, max(0, int(np.searchsorted(ts_, tt))))
            v = float(np.hypot(*vs_[i]))
            heat = min(1.0, max(0.0, math.log(max(v, 1.0) / 15e3) / math.log(6.0)))
            if self.state == "flight":
                self._draw_obstacle_pull(surf, world[0], tt)
            draw_comet(surf, ui, pts, heat)
            x, y = int(pts[0][0]), int(pts[0][1])
            if self.state == "flight":
                ui.blit(surf, "YOUR SHOT", (x + ui.px(12), y - ui.px(8)), "tiny", (255, 255, 255), True)
        if self.state == "outcome" and pred.kind != "hit" and math.isfinite(pred.t_closest) and eph.alive[self.T]:
            # Where the target was when the shot passed closest.
            p = self.cam.to_screen(pred.closest_pos)
            g = self.cam.to_screen(eph.positions(pred.t_closest)[self.T])
            pts = np.linspace(p, g, 30)
            for i in range(0, 29, 2):
                draw_polyline(surf, pts[i:i + 2], (230, 220, 240), 1)
            ui.blit(surf, f"missed by {fmt_dist(pred.closest)}", ((p[0] + g[0]) / 2 + ui.px(8),
                    (p[1] + g[1]) / 2), "small", (230, 220, 240), True)
            col = lerp_color(BG, BODIES[self.T].color, 0.9)
            gr = int(max(body_px(ui, self.T, eph.radius[self.T], self.cam.scale), ui.px(6)))
            pygame.draw.circle(surf, col, (int(g[0]), int(g[1])), gr, 2)
            ui.blit(surf, f"{BODIES[self.T].name} was here", (g[0] + gr + ui.px(5), g[1] - ui.px(7)), "small",
                    col, True)

    def _draw_hot_cold(self, surf, pred: Prediction, tt: float):
        """The target's ring warms from icy blue to red-hot as the shot closes in."""
        eph, T, ui = self.eph, self.T, self.app.ui
        if not eph.alive[T]:
            return
        P = eph.positions(tt)
        off = self.flight_offsets()
        if off is not None:
            P = P + off
        H = hitbox_radius(eph.radius[T], T)
        d = float(np.hypot(*(pred.position(tt) + self.shot_shift(tt) - P[T])))
        c = min(1.0, max(0.0, 1.0 - math.log10(max(d / H, 1.0)) / math.log10(40.0)))
        if c <= 0.02:
            return
        col = lerp_color((90, 160, 255), (255, 70, 30), c)
        g = self.cam.to_screen(P[T])
        r = max(ui.px(18), H * self.cam.scale)
        if r > 4000:
            return
        pulse = 0.5 + 0.5 * math.sin(self.clock * (4 + 10 * c))     # game time: slows in slow motion
        for k in range(3):
            rr = int(r + ui.px(4 + 6 * k) * (1 + pulse * c))
            pygame.draw.circle(surf, lerp_color(BG, col, c * (1 - k / 3)), (int(g[0]), int(g[1])), rr,
                               max(1, ui.px(2 + 3 * c) - k))
        if c > 0.5:
            blit_glow(surf, g, min(ui.px(30) + int(r * 0.6), ui.px(260)),
                      tuple(int(x * (c - 0.5)) for x in col))

    def _draw_topbar(self, surf):
        ui = self.app.ui
        r = surf.get_rect()
        bar = pygame.Rect(0, 0, r.w, self.top_h)
        pygame.draw.rect(surf, (10, 13, 26), bar)
        pygame.draw.line(surf, PANEL_EDGE, (0, bar.bottom - 1), (r.w, bar.bottom - 1))
        self.btn_menu.draw(surf, ui)
        self.btn_help.draw(surf, ui)
        name = BODIES[self.T].name.upper()
        label = (f"SECTOR {self.sector.n}:  {name}" if self.sector is not None
                 else f"TARGET {self.level_index + 1}:  {name}")
        ui.blit(surf, label, (ui.px(222), bar.centery), "h2", TEXT, True, "midleft")
        days = (self.world_t - EPOCH_T) / DAY
        ui.blit(surf, fmt_date(self.world_t), (bar.centerx, bar.centery - ui.px(8)), "h2", TEXT, True, "center")
        ui.blit(surf, f"day {days:,.0f} of the mission", (bar.centerx, bar.centery + ui.px(12)), "tiny", DIM,
                anchor="center")
        x = r.w - ui.px(16)
        if self.endless is not None or self.score_goal > 0:
            txt = (f"run {self.score_shown:,.0f} pts" if self.endless is not None
                   else f"score {self.score_shown:,.0f}")
            img = ui.text(txt, "body" if self.score_kick > 0.05 else "small", GOLD, True)
            if self.score_kick > 0.05:
                k = 1 + 0.25 * self.score_kick
                img = pygame.transform.smoothscale(img, (int(img.get_width() * k), int(img.get_height() * k)))
            self._score_pos = (x - img.get_width() // 2, bar.centery)
        else:
            best = self.app.save.best.get(BODIES[self.T].name, 0)
            img = ui.text(f"best {best:,}" if best else "no best yet", "small", GOLD if best else FAINT)
        surf.blit(img, img.get_rect(midright=(x, bar.centery)))
        x -= img.get_width() + ui.px(26)
        for k in range(SHOTS_PER_LEVEL):
            filled = k < self.shots_left
            c = (x - k * ui.px(16), bar.centery)
            pygame.draw.circle(surf, ACCENT if filled else (50, 58, 90), c, ui.px(5), 0 if filled else 1)
        ui.blit(surf, "SHOTS", (x - SHOTS_PER_LEVEL * ui.px(16) - ui.px(4), bar.centery), "small", DIM,
                anchor="midright")

    def _section(self, surf, y, title, right_text: str = ""):
        ui = self.app.ui
        x = self.panel.x + ui.px(16)
        right = self.panel.right - ui.px(16)
        img = ui.text(title, "tiny", FAINT, True)
        surf.blit(img, (x, y))
        x_end = right
        if right_text:
            room = right - (x + img.get_width() + ui.px(24))
            rr = ui.blit_fit(surf, right_text, (right, y), room, "tiny", DIM, anchor="topright")
            x_end = rr.x - ui.px(8)
        if x_end > x + img.get_width() + ui.px(8):
            pygame.draw.line(surf, (40, 48, 80), (x + img.get_width() + ui.px(8), y + img.get_height() // 2),
                             (x_end, y + img.get_height() // 2))

    def _draw_panel(self, surf):
        ui, eph, T = self.app.ui, self.eph, self.T
        ui.panel(surf, self.panel)
        x = self.panel.x + ui.px(16)
        right = self.panel.right - ui.px(16)
        # ---- target
        self._section(surf, self.y_target, "TARGET")
        b = BODIES[T]
        y = self.y_target + ui.px(16)
        pygame.draw.circle(surf, b.color, (x + ui.px(9), y + ui.px(11)), ui.px(8))
        ui.blit(surf, b.name, (x + ui.px(26), y + ui.px(1)), "h2", TEXT, True)
        if eph.alive[T]:
            M, R = eph.mass[T], eph.radius[T]
            P = eph.positions(self.t_launch)
            ui.blit(surf, f"{fmt_dist(float(np.hypot(*(P[T] - self.site_pos()))))} from you",
                    (right, y + ui.px(4)), "small", DIM, anchor="topright")
            hp = eph.hp[T]
            ui.blit(surf, "Integrity", (x, y + ui.px(26)), "small", DIM)
            bar = pygame.Rect(x + ui.px(70), y + ui.px(30), right - x - ui.px(118), ui.px(8))
            pygame.draw.rect(surf, (36, 44, 74), bar, border_radius=ui.px(4))
            fill = bar.copy()
            fill.w = max(1, int(bar.w * hp))
            pygame.draw.rect(surf, lerp_color(BAD, GOOD, hp), fill, border_radius=ui.px(4))
            ui.blit(surf, self._pct(hp), (right, y + ui.px(26)), "small", TEXT, True, "topright")
            ui.blit_fit(surf, f"Shatters with {fmt_energy(hp * binding_energy(M, R))}",
                        (x, y + ui.px(44)), right - x, "tiny", GOLD)
        # ---- launch site
        self._section(surf, self.y_site, "LAUNCH SITE")
        self.btn_earth.style = "primary" if self.site is None and not self.placing else "normal"
        self.btn_station.style = "primary" if (self.site is not None or self.placing) else "normal"
        self.btn_earth.draw(surf, ui)
        self.btn_station.draw(surf, ui)
        if self.placing:
            status, col = "Click the map to place the station.", ACCENT
        elif self.site is None:
            vesc = self.escape_speed()
            status = f"From Earth: needs {fmt_speed(vesc, 3, self.speed_unit)} to escape"
            col = BAD if self.speed < vesc else DIM
        else:
            why = self.station_problem(self.site)
            status = why or (f"Station {fmt_dist(float(np.hypot(*self.site)))} from the Sun, "
                             f"orbiting at {fmt_speed(float(np.hypot(*station_velocity(self.site))))}")
            col = BAD if why else DIM
        ui.blit_fit(surf, status, (x, self.y_site_status), right - x, "tiny", col)
        # ---- shot
        e_launch = 0.5 * self.mass * max(self.speed, SCORE_MIN_SPEED) ** 2
        self._section(surf, self.y_shot, "YOUR SHOT", "energy: " + fmt_energy(e_launch))
        su = next(u for u in SPEED_REFS if u.key == self.speed_unit)
        mu_ = next(u for u in MASS_REFS if u.key == self.mass_unit)
        ui.blit(surf, "Launch speed", (x, self.y_speed), "body", TEXT)
        self.f_speed.draw(surf, ui)
        self.speed_slider.draw(surf, ui)
        ui.blit(surf, "vs Earth" if self.site is None else "vs station", (x, self.y_speed + ui.px(18)),
                "tiny", FAINT)
        ui.blit_fit(surf, f"{su.one} = {su.what}", (x, self.speed_slider.rect.bottom + ui.px(4)), right - x,
                    "tiny", FAINT)
        ui.blit(surf, "Mass", (x, self.y_mass), "body", TEXT)
        self.f_mass.draw(surf, ui)
        self.mass_slider.draw(surf, ui)
        ui.blit_fit(surf, f"1 {mu_.one} = {mu_.what};  a ball {2 * slug_radius(self.mass) / 1e3:,.0f} km across",
                    (x, self.mass_slider.rect.bottom + ui.px(4)), right - x, "tiny", FAINT)
        ui.blit(surf, "Direction", (x, self.y_dir), "body", TEXT)
        self.f_angle.draw(surf, ui)
        pro = prograde_angle(eph, self.t_launch, self.site)
        sp = self.site_pos()
        sun_a = math.atan2(-sp[1], -sp[0])
        self.dial.draw(surf, ui, self.angle + pro, pro, sun_a)
        tx = self.dial.rect.right + ui.px(44)
        ty = self.dial.rect.centery - ui.px(22)
        ui.blit(surf, "degrees from prograde", (tx, ty), "tiny", DIM)
        ui.blit(surf, "drag the dial, click the map,", (tx, ty + ui.px(16)), "tiny", FAINT)
        ui.blit(surf, "Left/Right (+Shift, +Ctrl),", (tx, ty + ui.px(30)), "tiny", FAINT)
        ui.blit(surf, "or type an exact value", (tx, ty + ui.px(44)), "tiny", FAINT)
        ui.blit(surf, "Launch date", (x, self.y_date), "body", TEXT)
        self.f_date.draw(surf, ui)
        waited = (self.t_launch - self.t_min) / DAY
        ui.blit(surf, f"+{waited:,.0f} days" if waited >= 0.5 else "earliest",
                (x, self.y_date + ui.px(16)), "tiny", FAINT)
        for btn in self.btn_date + [self.btn_wait]:
            btn.draw(surf, ui)
        # ---- last shot
        self._section(surf, self.y_last, "LAST SHOT")
        y = self.y_last + ui.px(18)
        if self.history:
            h = self.history[-1]
            for text, color in h["lines"][:4]:
                for line in ui.wrap(text, "small", right - x)[:3]:
                    if y > self.btn_fire.rect.y - ui.px(18):
                        break
                    ui.blit(surf, line, (x, y), "small", color)
                    y += ui.px(16)
        else:
            for line in ui.wrap("The tracking line shows only the first part of the flight. "
                                "Fire, then use the miss report to correct.", "small", right - x):
                ui.blit(surf, line, (x, y), "small", DIM)
                y += ui.px(16)
        # ---- fire
        ok_site = self.site is None or self.station_problem(self.site) is None
        self.btn_fire.enabled = self.state == "aim" and eph.alive[T] and ok_site and not self.placing
        self.btn_fire.label = ("CALIBRATING..." if self.calib is not None and not self.calib.done
                               else "LAUNCHING..." if self.fire_pending else "FIRE")
        self.btn_fire.draw(surf, ui)

    def _draw_flight_panel(self, surf):
        ui = self.app.ui
        pred = self.flight_pred
        ui.panel(surf, self.panel)
        x = self.panel.x + ui.px(16)
        right = self.panel.right - ui.px(16)
        y = self.panel.y + ui.px(16)
        self._section(surf, y, f"SHOT {self.shots_fired}")
        y += ui.px(24)
        if self.state == "flight":
            tt = min(self.flight_t, pred.t_play_end)
        else:
            tt = pred.t_hit if pred.kind in ("hit", "other") else pred.t_play_end
        rows = [("Flight time", fmt_span(tt - pred.params.t0)),
                ("Mass", fmt_mass(pred.params.mass)),
                ("Launch speed", fmt_speed(pred.params.speed))]
        p = pred.position(tt)
        ts, rs, vs = pred.path()
        i = min(len(ts) - 1, max(0, int(np.searchsorted(ts, tt))))
        v = vs[i]
        P, V = self.eph.state(tt)
        rows.append(("Speed vs Sun", fmt_speed(float(np.hypot(*v)))))
        rows.append(("Distance from Sun", fmt_dist(float(np.hypot(*p)))))
        if self.eph.alive[self.T]:
            rows.append((f"To {BODIES[self.T].name}", fmt_dist(float(np.hypot(*(p - P[self.T]))))))
            rows.append((f"Speed vs {BODIES[self.T].name}", fmt_speed(float(np.hypot(*(v - V[self.T]))))))
            rows.append((f"{BODIES[self.T].name} integrity", self._pct(self.eph.hp[self.T])))
        for label, val in rows:
            ui.blit(surf, label, (x, y), "body", DIM)
            ui.blit(surf, val, (right, y), "body", TEXT, True, "topright")
            y += ui.px(24)
        y += ui.px(10)
        if self.state == "flight":
            ui.blit(surf, "hold Space to speed up,  S to skip", (x, y), "small", FAINT)
        elif self.state == "knockout":
            ui.blit(surf, "S to skip", (x, y), "small", FAINT)
        elif self.history:
            for text, color in self.history[-1]["lines"][:5]:
                for line in ui.wrap(text, "small", right - x)[:3]:
                    ui.blit(surf, line, (x, y), "small", color)
                    y += ui.px(17)

    def _draw_map_hud(self, surf):
        ui = self.app.ui
        r = self.cam.rect
        if self.state == "aim":
            hint = ("wheel zoom  -  drag pan  -  click: aim" + ("" if not self.placing else " / place station") +
                    "  -  P station, E Earth  -  1 / 2 / 3 views  -  Space fire")
            ui.blit(surf, hint, (r.x + ui.px(14), r.bottom - ui.px(14)), "tiny", FAINT, anchor="bottomleft")
        target_px = ui.px(120)
        m = target_px / self.cam.scale
        unit, um = ("AU", AU) if m >= 0.02 * AU else ("km", 1000.0)
        val = m / um
        base = 10 ** math.floor(math.log10(val))
        nice = next(k * base for k in (5, 2, 1) if k * base <= val)
        px = nice * um * self.cam.scale
        x2, y = r.right - ui.px(18), r.bottom - ui.px(18)
        pygame.draw.line(surf, DIM, (x2 - px, y), (x2, y), 1)
        pygame.draw.line(surf, DIM, (x2 - px, y - ui.px(4)), (x2 - px, y + ui.px(4)), 1)
        pygame.draw.line(surf, DIM, (x2, y - ui.px(4)), (x2, y + ui.px(4)), 1)
        label = f"{nice:,.0f} {unit}" if nice >= 1 else f"{nice:g} {unit}"
        ui.blit(surf, label, (x2 - px / 2, y - ui.px(6)), "tiny", DIM, anchor="midbottom")

    def _draw_result(self, surf):
        ui = self.app.ui
        r = surf.get_rect()
        ui.veil(surf, (4, 6, 14, 120 if self.knock is not None else 150))
        box = pygame.Rect(0, 0, ui.px(600), ui.px(440))
        box.center = (r.centerx, r.centery + ui.px(20))
        res = self.result
        ui.panel(surf, box, PANEL, 240, GOLD if res["win"] else PANEL_EDGE)
        name = BODIES[self.T].name.upper()
        y = box.y + ui.px(24)
        if self.endless is not None:
            self._draw_endless_result(surf, box, res)
        elif res["win"]:
            title = {"destroyed": f"{name} DESTROYED", "knocked": f"{name} KNOCKED OUT OF ORBIT",
                     "unbound": f"{name} FLUNG OUT OF ORBIT"}[res["kind"]]
            ui.blit(surf, title, (box.centerx, y), "h1", GOLD, True, "midtop")
            y += ui.px(36)
            ui.blit(surf, res.get("how", ""), (box.centerx, y), "small", DIM, anchor="midtop")
            y += ui.px(26)
            draw_stars(surf, ui, (box.centerx, y + ui.px(14)), res["stars"], 15)
            y += ui.px(40)
            ui.blit(surf, f"{self._count_up(res['score']):,} points", (box.centerx, y), "big", TEXT, True, "midtop")
            y += ui.px(52)
            if res["new_best"]:
                ui.blit(surf, "NEW BEST", (box.centerx, y - ui.px(8)), "small", GOOD, True, "midtop")
                y += ui.px(14)
            rows = [(f"{BODIES[self.T].name} beaten", f"+{WIN_POINTS:,}"),
                    ("Efficiency (lighter, slower shots)", f"+{res['eff']:,}"),
                    (f"Shots to spare ({res['spare_n']})", f"+{res['spare']:,}"),
                    ("Trick bonus", f"+{res['style']:,}"),
                    (f"Winning shot, from {res['site']}", f"{fmt_mass(res['mass'])} at {fmt_speed(res['speed'])}"),
                    ("Flight", fmt_span(res["flight"]))]
            if res["kind"] == "destroyed" and res["v_imp"] > 0:
                rows.append(("Final blow", ("dead-on" if res["direct"] else "graze") +
                             f" at {fmt_speed(res['v_imp'])}"))
            for k, (a, b) in enumerate(rows):
                if self._reveal(k) is None:
                    break
                ui.blit(surf, a, (box.x + ui.px(32), y), "small", DIM)
                ui.blit(surf, b, (box.right - ui.px(32), y), "small", GOLD if k < 4 else TEXT, anchor="topright")
                y += ui.px(19)
            lv = self.level
            nxt = lv.stars[0] if res["stars"] < 2 else lv.stars[1] if res["stars"] < 3 else None
            if nxt:
                ui.blit(surf, f"{nxt:,} points for the next star: spend less energy (lighter, slower shots).",
                        (box.centerx, y + ui.px(6)), "tiny", FAINT, anchor="midtop")
        else:
            ui.blit(surf, "OUT OF SHOTS", (box.centerx, y), "h1", BAD, True, "midtop")
            y += ui.px(60)
            hp = self.eph.hp[self.T] if self.eph.alive[self.T] else 0.0
            for line in ui.wrap(f"{BODIES[self.T].name} survives with {self._pct(hp)} integrity. Study where "
                                "your shots went - they are still drawn on the map - and try again.",
                                "body", box.w - ui.px(80)):
                ui.blit(surf, line, (box.centerx, y), "body", DIM, anchor="midtop")
                y += ui.px(22)
        for b in self.overlay_buttons:
            b.draw(surf, ui)

    def _draw_endless_result(self, surf, box, res):
        ui, run = self.app.ui, self.endless
        y = box.y + ui.px(24)
        name = BODIES[self.T].name.upper()
        if res["win"]:
            ui.blit(surf, f"SECTOR {self.sector.n} CLEARED", (box.centerx, y), "h1", GOLD, True, "midtop")
            y += ui.px(36)
            how = {"destroyed": f"{name} destroyed", "knocked": f"{name} knocked out of orbit",
                   "unbound": f"{name} flung out of orbit"}[res["kind"]]
            ui.blit(surf, how, (box.centerx, y), "small", DIM, anchor="midtop")
            y += ui.px(26)
            draw_stars(surf, ui, (box.centerx, y + ui.px(14)), res["stars"], 15)
            y += ui.px(40)
            ui.blit(surf, f"+{self._count_up(res['score']):,} points", (box.centerx, y), "big", TEXT, True, "midtop")
            y += ui.px(52)
            rows = [("Win + efficiency + spare shots", f"{res['base']:,}"),
                    ("Trick bonus", f"+{res['style']:,}"),
                    ("COMBO", f"x{res['mult']:g}"),
                    ("Sector bonus", f"+{15 * (self.sector.n - 1)}%"),
                    ("Run total", f"{run.total:,} pts"),
                    ("Sectors cleared", f"{run.cleared}")]
            nxt = run.ready(run.n + 1)
            foot = ("Next sector charted. Ready when you are." if nxt is not None
                    else "Charting the next sector...")
        else:
            ui.blit(surf, "RUN OVER", (box.centerx, y), "h1", BAD, True, "midtop")
            y += ui.px(44)
            prev = (run.best_before or {}).get("sectors", 0)
            if run.cleared > prev:
                hook, hc = "NEW BEST RUN!", GOOD
            elif prev and run.cleared == prev:
                hook, hc = "TIED YOUR BEST - ONE MORE BEATS IT", GOLD
            elif prev and run.cleared == prev - 1:
                hook, hc = "ONE AWAY FROM YOUR BEST!", GOLD
            elif prev:
                hook, hc = f"{prev - run.cleared} sectors short of your best", DIM
            else:
                hook, hc = "", DIM
            if hook:
                pulse = 0.75 + 0.25 * math.sin(self.result_age * 5)
                ui.blit(surf, hook, (box.centerx, y - ui.px(4)), "h2", lerp_color(BG, hc, pulse), True, "midtop")
            y += ui.px(26)
            ui.blit(surf, f"{run.cleared} sector{'s' if run.cleared != 1 else ''} cleared", (box.centerx, y),
                    "big", TEXT, True, "midtop")
            y += ui.px(52)
            hp = self.eph.hp[self.T] if self.eph.alive[self.T] else 0.0
            rows = [("Run total", f"{run.total:,} pts"),
                    (f"{BODIES[self.T].name} survived with", self._pct(hp))]
            eb = self.app.save.endless_best
            rows.append(("Best run", f"{eb['sectors']} sectors, {eb['score']:,} pts"))
            rows.append(("Best combo this run", f"x{1 + min(7, run.best_combo)}"))
            foot = "Press R for a new run. Look for slingshots round the dark stars."
        if res.get("new_best") and res["win"]:
            ui.blit(surf, "NEW BEST RUN", (box.centerx, y - ui.px(8)), "small", GOOD, True, "midtop")
            y += ui.px(16)
        for k, (a, b) in enumerate(rows):
            slam = res["win"] and a == "COMBO"
            shown = self._reveal(k, "slam" if slam and res["mult"] > 1 else "tick")
            if shown is None:
                break
            if slam:
                col = combo_color(int(res["mult"]) - 1)
                img = ui.text(b, "h1", col, True)
                pop = 1.0 + 1.2 * max(0.0, 1.0 - shown)            # slams down from big
                if pop > 1.01:
                    img = pygame.transform.smoothscale(img, (int(img.get_width() * pop), int(img.get_height() * pop)))
                ui.blit(surf, "Combo", (box.x + ui.px(32), y), "small", DIM)
                surf.blit(img, img.get_rect(midright=(box.right - ui.px(32), y + ui.px(8))))
                y += ui.px(26)
                continue
            ui.blit(surf, a, (box.x + ui.px(32), y), "small", DIM)
            ui.blit(surf, b, (box.right - ui.px(32), y), "small", TEXT, anchor="topright")
            y += ui.px(19)
        ui.blit(surf, foot, (box.centerx, y + ui.px(6)), "tiny", FAINT, anchor="midtop")

    def _draw_callouts(self, surf):
        """The trick chain, stacked in the middle: the newest pops in big at
        the bottom and pushes the older ones up as they fade."""
        ui = self.app.ui
        base_y = self.cam.rect.y + int(self.cam.rect.h * 0.30)
        cx = self.cam.rect.centerx
        n = len(self.callouts)
        for i, c in enumerate(self.callouts):
            up = n - 1 - i                                   # 0 = newest
            a = min(1.0, c["age"] / 0.08, (1.5 - c["age"]) / 0.4)
            if a <= 0:
                continue
            size = "big" if up == 0 else "h1"
            img = ui.text(c["text"], size, lerp_color(BG, c["col"], a), True)
            pop = 1.0 + (0.7 + 0.1 * min(c["k"], 4)) * max(0.0, 1.0 - c["age"] / 0.16)
            if pop > 1.01:
                img = pygame.transform.smoothscale(img, (int(img.get_width() * pop), int(img.get_height() * pop)))
            y = base_y - up * ui.px(44)
            rect = img.get_rect(center=(cx, y))
            if up == 0:
                blit_glow(surf, rect.center, max(ui.px(30), rect.w // 2),
                          lerp_color((0, 0, 0), c["col"], 0.35 * a))
            surf.blit(img, rect)
            if up == 0:
                ui.blit(surf, f"+{c['pts']}", (cx, rect.bottom + ui.px(2)), "h2", lerp_color(BG, GOLD, a), True,
                        "midtop")

    def _reveal(self, k: int, sound: str = "tick") -> Optional[float]:
        """Result rows appear one by one (with a tick each).  None: not yet;
        else 0..1 how far it has settled."""
        t = self.result_age - (0.35 + 0.22 * k)
        if t < 0:
            return None
        if k not in self._revealed:
            self._revealed.add(k)
            self.app.sounds.play(f"tick{min(15, 3 * k)}" if sound == "tick" else sound)
            if sound == "slam":
                self.cam.shake = max(self.cam.shake, self.app.ui.px(10))
                self.flash = max(self.flash, 0.25)
        return min(1.0, t / 0.18)

    def _count_up(self, value: int) -> int:
        f = min(1.0, max(0.0, (self.result_age - 0.15) / 1.1))
        return int(round(value * (1 - (1 - f) ** 3)))

    def _draw_help_overlay(self, surf):
        ui = self.app.ui

    # Darken the game screen
        ui.veil(surf, (4, 6, 14, 205))

        box = self.help_panel

    # Main window
        ui.panel(surf, box, PANEL, 245, GOLD)

        x = box.x + ui.px(30)
        y = box.y + ui.px(24)
        text_width = box.w - ui.px(60)

    # Title
        ui.blit(
            surf,
            "HOW TO PLAY",
            (box.centerx, y),
            "h1",
            TEXT,
            True,
            "midtop"
        )

        y += ui.px(55)

        sections = [
            (
                "1. AIM AND SPEED",
                "Click and hold anywhere on the map. Drag backwards "
                "to choose your launch direction. A longer pull "
                "means a faster shot."
            ),
            (
                "2. UNDERSTAND THE INDICATORS",
                "The arrow shows your launch direction. "
                "The circular ring shows your power. "
                "A fuller ring means a stronger, faster shot."
            ),
            (
                "3. ADJUST MASS",
                "Use the Mass slider in the bottom panel. "
                "Heavier shots carry more energy, but score less. "
            ),
            (
                "4. LAUNCH!",
                "Release the mouse button to fire. "
                "Watch the predicted trajectory and learn "
                "from every attempt."
            ),
        ]

        for heading, description in sections:

            ui.blit(
                surf,
                heading,
                (x, y),
                "h2",
                GOLD
            )

            y += ui.px(24)

            for line in ui.wrap(
                description,
                "body",
                text_width
            ):
                ui.blit(
                    surf,
                    line,
                    (x, y),
                    "body",
                    TEXT
                )

                y += ui.px(20)

            y += ui.px(10)

    # Close button
        self.btn_help_close.draw(surf, ui)

    def _draw_pause(self, surf):
        ui = self.app.ui
        r = surf.get_rect()
        ui.veil(surf, (4, 6, 14, 170))
        ui.blit(surf, "PAUSED", (r.centerx, self.overlay_buttons[0].rect.y - ui.px(50)), "h1", TEXT, True,
                "center")
        for b in self.overlay_buttons:
            b.draw(surf, ui)

    @staticmethod
    def _pct(x: float) -> str:
        x = max(0.0, x) * 100
        return f"{x:.0f}%" if x >= 1 else f"{x:.2g}%"

    def _draw_debris(self, surf):
        """Chunks: tumbling lit rocks, molten when fresh, the big ones
        trailing dust (see juice.DebrisLook)."""
        looks = getattr(self, "_debris_looks", {})
        self._debris_looks = {}
        fade = 1.0
        if self.state == "outcome" and not self.outcome_win:
            fade = min(1.0, max(0.0, 3.4 - self.outcome_age))      # gone by the end of the shot
        now = time.monotonic()
        for d in self.debris:
            if d.t_born > self.world_t + 1.0:
                continue
            look = looks.get(d.uid) or DebrisLook(len(d.r), d.color, seed=d.uid * 7919 + 13)
            self._debris_looks[d.uid] = look
            look.draw(surf, self.app.ui, self.cam, d, now, fade)

    def _hit_effect(self, b: int, big: bool, damage: float = 0.0, pos=None, vel=None, toward=None):
        """A planet that survives a hit: impact burst, and a cloud of chunks
        blasted off it (more damage, more chunks) that drift away for real."""
        ex = Explosion(self.app.ui, BODIES[b].color, "medium", seed=self.shots_fired + 7 * b)
        anchor = (lambda bb=b: self.eph.positions(self.world_t)[bb])
        self.effects.append((ex, anchor))
        ui = self.app.ui
        self.fx.append(Shockwave(anchor, (255, 220, 170), ui.px(160 if big else 110), 0.7, 5))
        if damage > 0:
            self.fx.append(FloatText(f"-{self._pct(damage)}", anchor, BAD, "big", 2.0, 80))
        if toward is not None and float(np.hypot(*toward)) > 0:
            self.dmg_dir[b] = (float(toward[0]), -float(toward[1]))     # world y up -> screen y down
        if pos is not None and damage > 0:
            # A violent burst of rock off the crater side that is gone in ~2.5 s,
            # so nothing is left floating around while you aim the next shot.
            tw = toward if toward is not None else np.zeros(2)
            self.fx.append(RockBurst(self.app.ui, BODIES[b].color, anchor, (float(tw[0]), -float(tw[1])),
                                     damage, seed=31 * self.shots_fired + b))
            if b == self.T:
                # Move in on the planet to watch the spray.
                H = hitbox_radius(self.eph.radius[b], b, True)
                self.cam.frame([pos], min_half=0.5 * H)
        self.flash = max(self.flash, 0.45 if big else 0.2)
        self.cam.shake = self.app.ui.px(10 if big else 6)
        self.app.sounds.play("thud")

    def _start_knockout(self, b, kind, t, old_rel, a_old, a_new, e_new, run, r_rel, v_rel):
        """Set up the cinematic: the old orbit stays as a ghost while the
        planet swings out along its new path."""
        parent = BODIES[b].parent
        mu = G * (self.eph.mass[parent] + self.eph.mass[b])
        p_old = 2 * math.pi * math.sqrt(a_old ** 3 / mu)
        if kind == "knocked":
            p_new = 2 * math.pi * math.sqrt(a_new ** 3 / mu)
            span = 0.45 * min(p_old, p_new)
        else:
            span = 3.0 * float(np.hypot(*r_rel)) / max(float(np.hypot(*v_rel)), 1.0)
        span = min(max(span, 3 * DAY), 60 * YEAR)
        self.knock = {"body": b, "kind": kind, "t0": t, "old_rel": old_rel, "parent": parent,
                      "a_old": a_old, "a_new": a_new, "e_new": e_new, "run": run,
                      "span": span, "dur": 7.0, "age": 0.0, "trail": []}

    def _knock_positions(self):
        """(current position, parent position) of the knocked-out body."""
        k, eph = self.knock, self.eph
        P = eph.positions(self.world_t)
        pp = P[k["parent"]] if eph.alive[k["parent"]] else np.zeros(2)
        if k["run"] is not None:
            return k["run"].r.copy(), pp
        return P[k["body"]].copy(), pp

    def _frame_knockout(self, snap=False):
        k, eph = self.knock, self.eph
        pos, pp = self._knock_positions()
        pts = [pos]
        # Lead the camera: also frame where the planet will be a moment from now.
        ahead = k["span"] / k["dur"] * 0.8
        if k["run"] is not None:
            pts.append(pos + k["run"].v * ahead)
        elif eph.alive[k["body"]]:
            pts.append(eph.positions(self.world_t + ahead)[k["body"]])
        if k["old_rel"] is not None:
            pts += list(k["old_rel"][::12] + pp)
        if k["kind"] == "knocked" and eph.alive[k["body"]]:
            new = eph.orbit_polyline(k["body"], self.world_t, 120)
            if new is not None:
                pts += list(new[::4] + pp)
        else:
            pts += [np.asarray(p) + pp for p in k["trail"][::4]]
        self.cam.frame(pts, margin=0.16, snap=snap)

    def _knockout_update(self, dt):
        k = self.knock
        k["age"] = min(k["dur"], k["age"] + dt)
        s = k["age"] / k["dur"]
        # Ease in, and end at exactly the result screen's pace (0.3 span/dur),
        # so the hand-over to the result screen doesn't lurch.
        self.world_t = k["t0"] + k["span"] * (2.7 * s * s - 1.7 * s ** 3)
        pos, pp = self._knock_positions()
        k["trail"].append(pos - pp)
        if len(k["trail"]) > 900:
            k["trail"] = k["trail"][::2]
        self._frame_knockout()
        if k["age"] >= k["dur"]:
            self.result_rate = 0.3 * k["span"] / k["dur"]
            self.state = "result"
            self._layout_overlay()


    def _is_tutorial(self):
        return self.endless is None and self.level_index < 3   

    def _compute_step(self):
        """Background work for this frame, most urgent first.

        1. The tracking line.  The one on screen is never removed: a new one
           is computed for the current settings and replaces it when ready
           (meanwhile the old one is turned and moved to follow the aim).
        2. The full flight, once the settings have stopped changing (or at
           once if FIRE was pressed).
        """
        start = time.perf_counter()
        cur = self._params()
        if self.preview_job is None and not self._preview_current(self.preview_shown, cur):
            #self.preview_job = PreviewTrack(self.eph, self.T, cur, self.level.horizon, PREVIEW_FRACTION)
            part = 1.5 if self._is_tutorial() else PREVIEW_FRACTION #heeereee
            self.preview_job = PreviewTrack(self.eph, self.T, cur, self.level.horizon, part)
        if self.preview_job is not None:
            if self.preview_job.advance(COMPUTE_BUDGET):
                self.preview_shown = self.preview_job
                self.preview_job = None
        if self.pred is None and (self.fire_pending or (
                self._preview_current(self.preview_shown, cur)
                and time.monotonic() - self.dirty_at > 0.25)):
            self.pred = Prediction(self.eph, self.T, cur, self.level.horizon)
        if self.pred is not None and not self.pred.done:
            left = (COMPUTE_BUDGET + 0.004 if self.fire_pending else COMPUTE_BUDGET) - (time.perf_counter() - start)
            self.pred.advance(max(0.002, left))
        if self.fire_pending and self.pred is not None and self.pred.done:
            # Size the shot so a hit always does real damage, then launch.
            if self.calib is None:
                self.calib = ShotCalibrator(self.eph, self.T, self.pred, self.level.horizon, MASS_RANGE)
            if not self.calib.done:
                left = COMPUTE_BUDGET + 0.004 - (time.perf_counter() - start)
                if not self.calib.advance(max(0.002, left)):
                    return
            self._apply_calibration()
            self._start_flight()

    def _apply_calibration(self):
        """Adopt what the shot calibrator settled on: the (heavier) mass, and
        the tiny aim nudge if the extra weight had bent it off the target."""
        cal, self.calib = self.calib, None
        if cal is None:
            return
        pred = cal.prediction
        self.pred = pred
        if cal.changed:
            old = cal.original.params.mass
            p = pred.params
            # Set directly: going through _set_mass would throw the shot away.
            self.mass = p.mass
            self.mass_slider.value = p.mass
            self.mass_unit = pick_unit(p.mass, MASS_REFS, self.mass_unit).key
            self.angle = p.angle
            what = f"at least {MIN_SHOT_DAMAGE:.0%} damage" if pred.damage >= MIN_SHOT_DAMAGE * 0.999 \
                else f"{pred.damage:.1%} damage (the most it can do)"
            msg = f"Mass auto-calibrated: {fmt_mass(old)} -> {fmt_mass(p.mass)} for {what}"
            if cal.reaimed:
                msg += ", aim nudged to stay on target"
            self._toast(msg, 4.5)
        elif cal.message:
            self._toast(cal.message, 4.0)

    def _preview_current(self, pv: Optional["PreviewTrack"], cur: ShotParams) -> bool:
        if pv is None or pv.eph_version != self.eph.version:
            return False
        p = pv.params
        return (p.t0 == cur.t0 and p.angle == cur.angle and p.speed == cur.speed and p.mass == cur.mass
                and p.site == cur.site)

    def _draw_knock(self, surf):
        """Ghost of the old orbit, the new orbit, and the planet's trail."""
        ui, eph, k = self.app.ui, self.eph, self.knock
        b = k["body"]
        pos, pp = self._knock_positions()
        col = BODIES[b].color
        if k["old_rel"] is not None:
            pts = self.cam.to_screen(k["old_rel"] + pp)
            ghost = lerp_color(BG, col, 0.55)
            for i in range(0, len(pts) - 1, 4):                     # dashed
                seg = pts[i:i + 3]
                if len(seg) >= 2:
                    draw_polyline(surf, seg, ghost, 1)
            lp = pts[len(pts) // 8]
            ui.blit(surf, "OLD ORBIT", (lp[0] + ui.px(6), lp[1]), "tiny", ghost, True)
        if k["kind"] == "knocked" and eph.alive[b]:
            new = eph.orbit_polyline(b, self.world_t, 360)
            if new is not None:
                pts = self.cam.to_screen(new + pp)
                draw_polyline(surf, pts, lerp_color(BG, GOLD, 0.8), 2)
                lp = pts[int(len(pts) * 0.6)]
                ui.blit(surf, "NEW ORBIT", (lp[0] + ui.px(6), lp[1]), "tiny", GOLD, True)
        if len(k["trail"]) > 1:
            pts = self.cam.to_screen(np.array(k["trail"]) + pp)
            n = len(pts)
            step = max(1, n // 40)
            for i in range(0, n - 1, step):
                f = i / max(1, n - 1)
                draw_polyline(surf, pts[i:i + step + 1], lerp_color(BG, GOLD, 0.25 + 0.75 * f), 2)

    def _draw_runaways(self, surf):
        ui = self.app.ui
        w, h = surf.get_size()
        for run in self.runaways:
            p = self.cam.to_screen(run.r)
            if not (-50 < p[0] < w + 50 and -50 < p[1] < h + 50):
                continue
            r = max(2, int(body_px(ui, run.body, self.eph.radius[run.body], self.cam.scale)))
            pygame.draw.circle(surf, BODIES[run.body].color, (int(p[0]), int(p[1])), r)
            ui.blit(surf, BODIES[run.body].name, (p[0] + r + ui.px(5), p[1] - r - ui.px(13)), "small",
                    GOLD if run.body == self.T else DIM, bold=run.body == self.T)

    def _draw_preview(self, surf):
        """The tracking line.  Always drawn: while a fresh one is being
        computed, the last one is moved to the current launch point and
        turned by the change in aim, so it follows the controls instantly.
        Dots mark the same round times as the target's path ("+30 d")."""
        ui = self.app.ui
        pv = self.preview_shown
        if pv is None:
            return
        ts, rs, vs = pv.path()
        if len(ts) < 2:
            return
        cur = self._params()
        current = self._preview_current(pv, cur)
        if current:
            pts_w = rs
            shift = None
        else:
            origin = launch_states(self.eph, cur.t0, [cur.angle], cur.speed, cur.mass, cur.site)[0][0]
            rot = (self.angle + prograde_angle(self.eph, self.t_launch, self.site)) - pv.world_angle
            rot = (rot + math.pi) % (2 * math.pi) - math.pi
            rel = rs - pv.origin
            c, s = (math.cos(rot), math.sin(rot)) if abs(rot) < math.radians(25) else (1.0, 0.0)
            rel = np.stack([c * rel[:, 0] - s * rel[:, 1], s * rel[:, 0] + c * rel[:, 1]], axis=1)
            pts_w = rel + origin
            shift = (c, s, pv.origin, origin)
        pts = self.cam.to_screen(pts_w)
        n = len(pts)
        #fade_from = 0.7
        fade_from = 1.01 #if self._is_tutorial() else 0.7     # full trajectory preview 
        chunk = max(2, n // 32)
        span = max(ts[-1] - ts[0], 1.0)
        for i in range(0, n - 1, chunk - 1):
            f = (ts[min(i, n - 1)] - ts[0]) / span
            col = lerp_color(TRAJ_A, TRAJ_B, f)
            a = 1.0 if f < fade_from else max(0.0, 1.0 - (f - fade_from) / (1 - fade_from))
            if not current:
                a *= 0.8
            draw_polyline(surf, pts[i:i + chunk], lerp_color(BG, col, a), 2 if a > 0.6 else 1)
        step = getattr(self, "aim_tick_step", 0.0)
        if step > 0:
            for tt in np.arange(ts[0] + step, ts[-1], step)[:12]:
                pw = hermite(ts, rs, vs, tt)
                if shift is not None:
                    c, s, o0, o1 = shift
                    d = pw - o0
                    pw = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]]) + o1
                p = self.cam.to_screen(pw)
                pygame.draw.circle(surf, (235, 240, 255), (int(p[0]), int(p[1])), ui.px(4))
                pass  # time-tick label off (less clutter)

    @staticmethod
    def _tick_step(span: float) -> float:
        """A round time step giving about 4-6 marks over `span` seconds."""
        for d in (1 / 24, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 50, 100, 200, 365.25, 730.5, 1826.25, 3652.5):
            if span / (d * DAY) <= 6:
                return d * DAY
        return 7305 * DAY

    @staticmethod
    def _tick_label(dt: float) -> str:
        if dt < 2 * DAY:
            return f"+{dt / 3600:.0f} h"
        if dt < 2 * YEAR:
            return f"+{dt / DAY:.0f} d"
        return f"+{dt / YEAR:.1f} y"

    def _draw_track(self, surf, body: int, t_from: float, t_to: float, t0: float, step: float,
                    color, arrows: bool = True, labels: bool = True, solid: bool = False):
        """A body's path between two times: dashed, with arrowheads showing
        which way it moves, and dots at round times after t0 ("+30 d")."""
        ui, eph = self.app.ui, self.eph
        if not eph.alive[body] or t_to <= t_from:
            return
        n = 240
        ts = np.linspace(t_from, t_to, n)
        pts = self.cam.to_screen(eph.positions(ts)[:, body])
        if solid:
            draw_polyline(surf, pts, color, 2)
        else:
            for i in range(0, n - 1, 4):
                draw_polyline(surf, pts[i:i + 3], color, 2)
        if arrows:
            seg = np.hypot(*(pts[1:] - pts[:-1]).T)
            cum = np.concatenate([[0.0], np.cumsum(seg)])
            gap = ui.px(90)
            for target in np.arange(gap * 0.6, cum[-1], gap):
                i = int(np.searchsorted(cum, target))
                if i <= 0 or i >= n:
                    continue
                p, q = pts[i - 1], pts[i]
                d = q - p
                L = float(np.hypot(*d))
                if L <= 0 or not (0 <= q[0] < surf.get_width() and 0 <= q[1] < surf.get_height()):
                    continue
                u = d / L
                k = ui.px(9)
                left = q - k * u + 0.6 * k * np.array([-u[1], u[0]])
                right = q - k * u - 0.6 * k * np.array([-u[1], u[0]])
                pygame.draw.polygon(surf, color, [tuple(q), tuple(left), tuple(right)])
        if labels and step > 0:
            first = t0 + step * math.ceil((t_from - t0) / step + 1e-9)
            for tt in np.arange(first, t_to + 1.0, step)[:12]:
                p = self.cam.to_screen(eph.positions(tt)[body])
                if not (0 <= p[0] < surf.get_width() and 0 <= p[1] < surf.get_height()):
                    continue
                pygame.draw.circle(surf, color, (int(p[0]), int(p[1])), ui.px(4))
                pygame.draw.circle(surf, BG, (int(p[0]), int(p[1])), ui.px(2))
                pass  # time-tick label off (less clutter)