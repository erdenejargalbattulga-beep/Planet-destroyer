# Planet Breaker: a guide to the code

This is a plain-English walk through the code. It tells you what each file is
for, what the important pieces inside it do, and how they fit together. It
does not explain every line. After reading it you should be able to open any
file and know roughly where you are.

---

## The big picture in 30 seconds

The game is a real solar system plus one rock that you throw.

1. **The planets move on their real orbits.** Their positions come from NASA/JPL
   orbit data, not from a simulation, so they are always exactly where they
   should be on any date.
2. **Your shot is simulated for real.** Once you launch it, the code steps it
   forward in time, adding up the gravity pull of the Sun, the planets, the
   Moon and Pluto at every step.
3. **When the shot touches a planet's hitbox, physics decides what happens:**
   - It may shatter the planet (enough energy).
   - It may damage the planet (some energy).
   - It may knock the planet off its orbit (enough push).
   - It may do nothing (too weak).
4. **Score: winning is what counts.** Every win is worth 1,000, plus a bonus
   for lighter, slower shots, plus 150 for every shot you did not need.

Everything else is presentation: drawing, menus, sliders, sounds and
animations.

---

## How the files depend on each other

Each file only imports from files *before* it in this chain, so nothing ever
imports in a circle:

```
physics -> levels -> endless -> saves / sounds -> ui -> effects -> screens -> app -> main
```

- `physics.py` knows nothing about the screen.
- `ui.py` knows how to draw, but not what the game rules are.
- `screens/play.py` uses all of them together.

Screens never import each other. When one screen wants to go to another, it
asks the App instead (`app.show_title()`, `app.show_levels()`,
`app.play(n)`).

---

## The life of one shot (follow this and you understand the game)

1. **You adjust speed, mass, direction or date** (`screens/play.py`, the
   `_set_*` and `_type_*` methods). Each change marks the current prediction
   as out of date (`_invalidate`).
2. **The tracking line is recomputed in the background** (`_compute_step`). A
   `PreviewTrack` (in `physics.py`) simulates the first part of the flight a
   few milliseconds per frame, so the game never freezes. The old line stays
   on screen until the new one is ready, so it never blinks out.
3. **Once you stop fiddling, the full flight is computed:** a `Prediction` runs
   the whole trip in the background, up to the level's time horizon.
4. **You press FIRE** (`fire` → `_start_flight`). First the `ShotCalibrator`
   (in `physics.py`) sizes the shot: if it would hit the target but do less
   than 5% damage (`MIN_SHOT_DAMAGE`), the mass is raised just enough, which
   is planet dependent, since binding energy grows as M²/R. If the heavier
   slug's gravity bends it off target, the aim is nudged by under a degree.
   A shot that misses outright is left alone. Then the game:
   - takes a snapshot of the solar system (`eph_before`), so a miss can be
     undone;
   - uses up one shot (CANCEL SHOT, or C, calls the shot back mid-flight:
     nothing it would have done happens and you get the shot back);
   - adds the shot's launch energy to your running total (this is what your
     score is based on).
5. **The flight plays out on screen.** The shot moves along the precomputed
   path. Planets the shot passes close to get visibly tugged by its gravity.
6. **The flight ends and `_resolve` judges it.** This is the referee. See the
   game rules below.
7. **Then one of two things happens:**
   - **Hit the target** (it took real damage): the game *continues* from that
     moment. The damage stays and time stays moved forward.
   - **Missed** (or the hit was too weak): the world is put back exactly as it
     was before the shot (`_restore_world`). Time rewinds to your launch
     moment with a short animation (`_rewind_update`), so every retry happens
     at the same moment.
8. **If the target was destroyed, knocked out or flung away, you win** (`_win`).
   Your score and stars are worked out and saved.

---

## The game rules, in one place

| Rule | Where it lives | What it says |
|---|---|---|
| Binding energy | `physics.binding_energy` | The energy needed to blow a planet apart completely: U = 3GM²/5R. Earth is 2.2×10³² J. |
| Impact energy | `physics.collision_energy` | ½ · (m·M/(m+M)) · v², where v is the shot's speed *relative to the planet* when it hits. |
| Integrity (HP) | `eph.hp[body]` | Starts at 100%. Each hit takes off (impact energy ÷ U). |
| Shatter | `_resolve` | If the impact energy beats the remaining integrity × U, the planet breaks apart. |
| **Minimum damage** | `physics.MIN_DAMAGE` (5%) | A hit must take off at least 5%. A weaker one bounces off, changes nothing, and counts as a miss (the world rewinds). A finishing blow on a planet that has less than 5% left still counts. |
| Hitbox | `physics.hitbox_radius` | Huge on purpose: the target counts as hit within 60 of its radii, or 4% of its orbit's size, whichever is bigger. Other planets: 15 radii. |
| Hit zones | `Prediction._classify_hit` | **Direct:** the shot touched the real surface. **Bullseye:** the inner 12% of the hitbox, full damage. **Outer:** the rest, 20–80% damage depending on how close to the centre. |
| Knocked out of orbit | `Ephemeris.orbit_change` | If a hit or a close pass changes the orbit's size by more than 20%, or makes it very stretched (eccentricity over 0.5), or frees the planet completely, that is a win too. |
| No-launch zone | `physics.no_launch_radius` | You can't put a launch station closer than 4 hitboxes to the target. |
| Score | `physics.level_score` | 1000 for the win + 1000 × (U ÷ launch energy)^0.2 (efficiency) + 150 per unused shot + trick points. Clean misses cost nothing (`levels.MISS_ENERGY_SHARE`); softening-up hits count half their energy (`levels.HIT_ENERGY_SHARE`). |
| Stars | `levels.stars_for` | 1 star for winning, 2 or 3 stars for beating that level's score thresholds (about 62% and 85% of the targeting computer's own shot winning first time). |

---

## Endless mode

Reached from the target screen (ENDLESS MODE, or press E). It uses the real
solar system every time. Each sector adds **obstacles** that pull or push the
**shot only**: the planets stay on their JPL orbits and never feel them.

- **The physics** (`physics.py`): an `Obstacle` is a point of gravity given in
  the *target's frame*. x points out from the target's parent (the Sun, or
  Earth for the Moon) and y points along its orbit, so the layout moves with
  the target. `ObstacleField` turns that frame into world positions, and
  `Flight._accel` adds its pull to the shot's equations of motion. A shot that
  touches a core ends with `end_reason == 4`, and its `Prediction.kind` is
  `"swallowed"`.
- **The kinds:** Dark Star (pulls; its core swallows the shot), Repulsor
  (negative gravity, softened so the push stays finite), Sentinel (a dark star
  circling the target), Twin Stars (a spinning pair), Gravity Mines (small and
  deadly, in a line). They unlock in sectors 1, 2, 3, 7 and 5.
- **Building a sector** (`endless.py`): pick a target. Fly the targeting
  computer's shot with no obstacles to learn the natural approach direction
  and arrival speed v. Put a blocker on that approach, then scatter the rest.
  Strengths come from GM = theta * H * v^2, so a pass at about 2 hitbox radii
  bends the shot by about theta radians on any planet, and theta grows with
  the sector number (about 0.84 rad, 48 degrees, in sector 1, up to 1.6). Finally
  the targeting computer must find a way through, or the obstacles are
  weakened and tried again.
- **Seeing the physics** (`screens/play.py`): a grid of space is dented
  round each obstacle by GM / v^2, the length over which it bends a passing
  shot (in for a pull, out for a push). In flight, a tether joins the shot to
  each obstacle gripping it, as bright as the real acceleration, with an arrow
  for the net push. `_obstacle_encounters` walks the integrated path for each
  pass: going in drops into bullet time, the closest pass jolts the camera,
  and coming out shows what it did to the shot (BENT 40 degrees, SLINGSHOT
  +2.1 km/s), measured from the shot's velocity relative to the target.
- **Running it:** `EndlessRun` builds sector n+1 on a background thread while
  you play sector n. `screens/sector_loading.py` covers the first wait.
  Later sectors are worth 15% more each. When you run out of shots the run
  ends, and the best run (sectors, points) is saved per profile.

---

## Juice: tricks, combo, payoff

- **Trick shots** (`style.py`): `find_tricks` reads the finished Prediction's
  path and returns what the shot did along the way, each with a time, a place
  and points. It looks for SLINGSHOT and HAIRPIN (bent round a dark star),
  CLOSE CALL (passed near a core), SENTINEL DODGE, THREAD THE NEEDLE (between
  the twins), MINEFIELD RUN, BANK SHOT (off a repulsor, then a hit), planet
  ASSIST, and DIRECT HIT or BULLSEYE.
  The trajectory is computed before it is shown, so `_pop_trick` calls each
  one out right as the shot gets there. Every trick in a chain rings a note
  higher and stacks up the middle of the screen. Tricks only score
  (`_bank_tricks`) if that shot hits the target. A one-shot clear adds 250.
- **Combo** (endless only, `EndlessRun.combo`): a hit with tricks adds +1, and
  a one-shot clear adds +1 more. Any shot that misses the target resets it.
  The multiplier is x(1 + combo), up to x8. Sector score is
  (base + tricks) x combo x sector bonus. The `pulse` loop gets louder as the
  combo climbs.
- **Payoff:** about 1.6 s before a hit on the target the game drops into slow
  motion (`braced`, `_brace_scale`): game time sinks to 15% within a tenth of
  a second, so the shot, sparks, rings and pulses all slow together, while
  the camera (in real time) pushes in on the shot and the spot it will strike.
  A vignette darkens the sky round the action, cinema bars slide in, a
  lock-on reticle closes on the impact point and the `whoosh` swells, then
  the impact slams. Score gems (`ScoreGem`)
  fly from the broken planet into the score on the card. The integrity bar
  sheds chunks (`BarChunks`) and drains a white ghost behind it. Result rows
  reveal one by one, the total counts up, and the combo row slams in.
- **Fast retries:** any key or click skips the replay of a miss, the rewind
  takes 0.7 s, and R or Space starts a new endless run. The run-over screen
  says how close you came to your best.
- **Sounds** are synthesized in `sounds.py` like the rest: `chime0-11`
  (a rising pentatonic scale), `tick0-15`, `crack`, `slam`, `whoosh`, `gem`,
  and the looping `pulse`.

---

## File by file

### `main.py`: the front door

This is what you run (`python main.py`).

- The long text at the top explains the game and its physics. It is the
  "manual".
- `main()` reads command-line options:
  - `--selftest` runs the physics checks without opening a window.
  - `--size`, `--ui-scale` and `--fullscreen` set up the window.
- If pygame is missing, it tells you how to install it instead of crashing.
- Then it creates the `App` and starts it.

### `app.py`: the window and the heartbeat

`App` owns the game window and the **main loop** (`run`). About 120 times a
second, the loop:

1. reads the keyboard and mouse events and passes them to the current screen;
2. calls `scene.update(dt)`, which moves things forward by `dt` seconds;
3. calls `scene.draw(screen)` and shows the result.

It also:

- holds things every screen shares: the `UI` (fonts and scaling), the sounds,
  the save file and the help overlay;
- switches screens (`goto`, `show_title`, `show_levels`, `play`);
- handles window resizing and F11 fullscreen.

If a screen throws an error, `_report` logs it and the window stays alive
instead of crashing.

### `physics.py`: the engine (the biggest and most important file)

Nothing in here draws anything. It is pure maths, and it splits into a few
parts.

**1. Constants and bodies.**
- Units are seconds, metres and kilograms. `DAY` and `YEAR` are there for
  convenience.
- `GAME_EPOCH` is 1 November 2026; every level starts there.
- `BodyInfo` / `BODIES` list the 11 bodies (Sun, 8 planets, Moon, Pluto) with
  their real mass, radius, colour and parent (the Moon's parent is Earth,
  everyone else's is the Sun).
- The hitbox and game-rule numbers sit at the top, so they are easy to tune:
  `HITBOX_RADII`, `BULLSEYE`, `KNOCKOUT_DA`, `MIN_DAMAGE`, and so on.

**2. Small formulas.**
- `binding_energy`, `collision_energy` and `slug_radius` (how big a ball of
  rock your shot is).
- `level_score` and `shot_score`.
- `required_mass`: the lightest shot that would shatter a planet at a given
  speed.
- `min_damage_energy`: the least energy that counts as a hit (5% of U).

**3. `Ephemeris`: where every planet is, at any time.**
- It stores each orbit as six numbers (the "Keplerian elements": size,
  stretch, tilt and so on), plus how slowly they drift over centuries. These
  come from JPL.
- `positions(t)` and `state(t)` solve Kepler's equation to turn those numbers
  into positions and velocities.
- When a shot changes a planet's orbit, `set_orbit_from_state` recalculates
  the six numbers from the planet's new position and velocity, so the planet
  carries on along its new path forever.
- `orbit_change` measures how much an orbit changed, and decides between
  "kept", "knocked" and "unbound".
- `destroy`, `add_mass` (the planet swallowed your shot) and `copy` (for the
  rewind snapshot) do what their names say.

**4. `EphemerisTable`: a speed-up.**
Solving Kepler's equation thousands of times per frame is slow. So the
planets' positions are precomputed every 6 hours, and the table fills in the
gaps with smooth (Hermite) interpolation. The result is accurate to about
100 metres, and much faster.

**5. Launching.**
- `launch_states` works out where the shot starts and how fast it is going,
  from Earth (200 km up, on top of Earth's own motion) or from a station.
- `station_velocity` gives a station its circular orbit around the Sun.
- `prograde_angle` is "the direction you are already moving", which is the
  zero point of the direction dial.

**6. `Flight`: simulating the shot.**
This is the heart of the physics.
- It steps the shot forward with an adaptive Dormand–Prince integrator: big
  steps in empty space, tiny steps near planets.
- At every step it adds up the gravity of every body.
- Each step is checked for touching a hitbox ("swept sphere": it checks the
  whole segment between steps, so a very fast shot can't skip through a
  planet).
- It also records how much the shot's own gravity tugged every planet along
  the way.

**7. `Prediction`, `PreviewTrack`: the game's view of a flight.**
- `ShotParams` is the shot's settings: date, angle, speed, mass and launch
  site.
- `Prediction` runs a full `Flight` and then sums up the result
  (`_finalize`):
  - what it hit, when, and at what relative speed (`v_imp`);
  - the impact energy;
  - which zone it hit (`_classify_hit`);
  - the closest miss;
  - how much it pushed each planet (`kick_at`, `displacement`).
- `PreviewTrack` is a cheaper version that only computes the first part of
  the path, for the tracking line.

Both run a few milliseconds at a time (`advance(budget)`), which is why the
game never freezes while thinking.

**8. `AimSolver`, `Planner`: a hidden auto-aim.**
These search for a direction and mass that would hit and shatter the target.
The player never sees them (auto-aim was removed on purpose). They are used
by the self-test to prove every level can be won.

**9. `Debris`, `Runaway`: things flying after a hit.**
- `Debris` handles the shards of a shattered planet. (`Debris.ejecta` still exists,
  but a hit now uses `juice.RockBurst` instead: a short burst of rock that is
  gone before you aim again.)
- Debris left over after a shot that didn't win fades out at the end of the
  shot and is cleared, so the sky is empty while you aim.
- Every chunk feels the gravity of the Sun and every intact planet and moon,
  and is absorbed if it crashes into one (`impacts` tells the screen to show
  a spark). Rewinding brings crashed chunks back.
- Left out on purpose: chunks pulling on each other (too slow, and too small
  to see), and the broken planet's own pull (built into the chunks' speed).
- `Debris.advance_all` moves all clouds together, at most `FRAME_STEPS`
  steps a frame. After a jump of years, the debris catches up over the next
  few frames instead of freezing the game.
- `Runaway` is a planet that has been flung out of its orbit and is now
  falling freely.

### `levels.py`: the nine targets

Each `Level` gives:

- the target body;
- a short blurb;
- a suggested launch speed;
- how far ahead in time a flight is followed (the "horizon");
- the scores needed for 2 and 3 stars.

The order is easiest first, measured by how forgiving the aim is (the share of
launch directions from Earth that hit): Moon, Venus, Mars, Mercury, Jupiter,
Uranus, Saturn, Neptune, Pluto.

It also holds the game-wide settings:

- 5 shots per level;
- the slider ranges for speed and mass;
- how far ahead the tracking line reaches;
- how many milliseconds of physics are allowed per frame.

### `saves.py`: remembering your best scores

`SaveData` reads and writes `~/.planet_breaker/save.json` (in your home
folder).

- `record(level, score)` keeps the best score for each level.
- `total_stars()` adds up your stars for the level select screen.

If the file is missing or broken, it simply starts fresh.

### `sounds.py`: beeps and booms with no audio files

`Sounds` builds every sound effect mathematically at start-up, from sine waves
and noise: click, launch, thud, boom, win, fail. `play(name)` plays one.
If there is no audio device, it stays silent instead of crashing.

### `ui.py`: everything about looks and units

**Colours and fonts.**
- The palette (`TEXT`, `DIM`, `GOLD`, `BAD`, `WARN`, ...).
- `UI` handles fonts and scaling for high-resolution screens
  (`px`, `text`, `blit`, `blit_fit` shrinks text to fit, `wrap`, `panel`).

**Relatable units.** The game never shows raw kg or km/s:
- `RefUnit`, with `MASS_REFS` / `SPEED_REFS`, are the ladders of comparisons
  (Great Pyramids, Everests, Earth atmospheres, Earth oceans, Moons, Earths...;
  jets, bullets, the ISS, Earth's orbit, the fastest probe...).
- `fmt_mass` and `fmt_speed` pick the best comparison.
- `fmt_energy` describes energy as "the Sun's output for N minutes" or "N
  dinosaur-killer impacts".
- `parse_ref` reads what you type back in, so you can type "2.5 Moons" or
  "3 x ISS".
- `fmt_dist`, `fmt_span` and `fmt_date` format distances, durations and dates.

**Widgets.** `Button`, `Slider`, `Dial` (the direction wheel), `TextField` (the
typed boxes) and `KeyRepeat` (holding an arrow key).

**`Camera`.**
- Converts between space coordinates (metres from the Sun) and screen
  pixels.
- Handles smooth zooming, panning and framing a set of points.

**Drawing the solar system.**
- `clip_segments` and `draw_polyline` draw long orbit lines without gaps or
  glitches when they run off-screen (this fixed the "Saturn walked off its
  orbit" bug).
- `orbit_screen_points` draws an orbit smoothly at any zoom.
- `WorldView.draw` draws the stars, the Sun's glow, every orbit and every
  planet.

### `effects.py`: explosions and banners

- `Explosion` is an expanding ring plus flying sparks. It comes in three
  sizes: big (shattered), medium (hit), small (knocked out).
- `Banner` is the big title that fades in and out ("DIRECT HIT", "MISSED",
  "MARS DESTROYED!").

### `screens/base.py`: the template for a screen

`Scene` is an empty base class with four methods every screen fills in:

- `layout()`: position things when the window size changes;
- `handle(event)`: react to keys and clicks;
- `update(dt)`: move time forward;
- `draw(surface)`: paint.

### `screens/menu.py`: title and level select

- `TitleScene` is the animated title screen with its buttons (Play, How to play,
  Quit).
- `LevelSelectScene` is the grid of nine targets with your stars and best
  scores. Clicking one calls `app.play(n)`.

### `screens/play.py`: the game itself (the second-biggest file)

`PlayScene` is one level being played. It works as a small state machine; the
current state is stored in `self.state`:

```
aim ──FIRE──> flight ──> outcome ──┬─ hit target ──────────> aim (continues from here)
                                   ├─ miss / too weak ─> rewind ─> aim (same moment as before)
                                   └─ win ─> knockout animation (if knocked out) ─> result
```

The rough map of the file, top to bottom:

**Set-up.**
- `__init__` creates the level, the world (`Ephemeris`) and the widgets.
- `_make_widgets` and `layout` place the right-hand panel and buttons.

**Your settings.**
- `_set_speed`, `_set_mass`, `_set_angle`, `_set_date` change the shot.
- `_type_*` handle the typed boxes.
- `use_earth`, `start_placing`, `place_station` and `station_problem` handle
  the launch site.

**Background thinking.**
- `_compute_step` runs every frame. It shares a small time budget between the
  tracking line and the full flight prediction.

**Firing and flying.**
- `fire` → `_start_flight` snapshot the world and start the flight.
- `_flight_update` moves the shot along the path.
- `skip_flight` jumps to the end.

**Judging.**
- `_resolve` is the referee (see the rules table above). It decides
  shatter / damage / knock-out / too weak, and writes the report lines you
  see under "LAST SHOT".
- Its helpers:
  - `_too_weak`: a hit that did less than 5%;
  - `_move_body`: give a planet a new velocity and check whether that knocks
    it out of orbit;
  - `_destroy`: shatter a planet into debris;
  - `_hit_effect`: the debris spray and explosion on a hit;
  - `_miss_lines`: "missed by X, so far inside/outside its orbit, ahead of/behind it";
  - `_win`: score and stars.

**After the shot.**
- `_outcome_update` follows the action for a moment.
- `_restore_world` and `_rewind_update` undo a miss.
- `_back_to_aim` gets you ready for the next shot.
- `_start_knockout`, `_knockout_update` and `_draw_knock` play the animation
  of a planet being knocked out of orbit (old orbit vs. new orbit).

**Input.** `handle`, `_key` and `_map_mouse` cover clicks, keys, dragging the
map, the mouse wheel and typing.

**Drawing.** `draw` calls, in order:
- the world;
- the hitbox zones (`_draw_zones`);
- your old shots (`_draw_history`, only those since the last hit);
- the tracking line (`_draw_preview`);
- the target's future path with arrows and time ticks (`_draw_track`);
- the flight (`_draw_flight_layer`);
- debris (`_draw_debris`);
- runaways;
- the top bar;
- the side panel (`_draw_panel`);
- and the result or pause screens on top.

### `screens/help.py`: the help overlay

`HELP_TEXT` is the text of the help screen, in sections (Goal, Aiming,
Score, View). `HelpOverlay` draws it on top of whatever screen you are on,
when you press H. To change what the help says, edit `HELP_TEXT`.

### `selftest.py`: proving the physics is right

`run_selftest()` (`python main.py --selftest`) runs about 20 checks without
opening a window. Among them:

- Earth is about 1 AU from the Sun.
- The Moon is 356,000–407,000 km away.
- The fast table agrees with the exact orbits.
- A circular orbit stays circular.
- A fast shot can't tunnel through a planet.
- The hidden solver can find a winning shot for the Moon and Mars.
- The knock-out rule works.
- The hit zones give the right damage.
- The 5% minimum is in place.
- Lighter, slower shots score more (and every win scores at least 1,000).

Every check prints PASS or FAIL. Run it after changing anything in
`physics.py`.

---

## Where to look when you want to change something

| I want to... | Go to |
|---|---|
| Make hitboxes bigger or smaller | `physics.py`: `HITBOX_RADII`, `HITBOX_ORBIT`, `BULLSEYE`, `OTHER_HITBOX` |
| Change the minimum damage per hit | `physics.py`: `MIN_DAMAGE` |
| Make knocking a planet out easier or harder | `physics.py`: `KNOCKOUT_DA`, `KNOCKOUT_E` |
| Change the score formula | `physics.py`: `level_score` |
| Add or edit a level, or change the star thresholds | `levels.py`: `LEVELS` |
| Give more or fewer shots | `levels.py`: `SHOTS_PER_LEVEL` |
| Change what happens on a hit | `screens/play.py`: `_resolve` |
| Change colours or fonts | `ui.py`, at the top |
| Add a new comparison unit ("Moons", "x ISS") | `ui.py`: `MASS_REFS` / `SPEED_REFS` |
| Make explosions bigger | `effects.py`: `Explosion.SIZES`, and `Debris.ejecta` in `physics.py` |
| Change the help text | `screens/help.py`: `HELP_TEXT` |
