"""Sound effects, synthesised at start-up (no audio files).
"""
from __future__ import annotations

import json
import random
import os
import numpy as np
import pygame


# =============================================================================
# Sound (synthesised, optional)
# =============================================================================
TARGET_DB = -21.0

class Sounds:
    """A few procedurally generated effects.  Silently does nothing if the
    audio device is unavailable."""

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.sounds = {}
        self.gains = {}
        self.loop_channel = None
        self.loop_name = ""
        self.music_channel = None
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(44100, -16, 2, 512)
            freq, size, channels = pygame.mixer.get_init()
            self._build(freq, size, channels)
            try:
                self._victory_sound()
            except Exception:
                pass
            try:
                self._measure_gains()
            except Exception as ecx:
                print("Could not level the music:", ecx)
        except Exception:
            self.sounds = {}

    def _build(self, sr, size, channels):
        rng = np.random.default_rng(3)

        def env(n, attack, decay):
            t = np.arange(n) / sr
            return np.minimum(1.0, t / max(attack, 1e-4)) * np.exp(-t / decay)

        def sweep(f0, f1, dur):
            n = int(sr * dur)
            f = np.linspace(f0, f1, n)
            return np.sin(2 * np.pi * np.cumsum(f) / sr)

        def brown(n):
            x = np.cumsum(rng.normal(0, 1, n))
            x -= np.convolve(x, np.ones(400) / 400, mode="same")
            return x / (np.max(np.abs(x)) + 1e-9)

        def make(x, vol):
            x = x / (np.max(np.abs(x)) + 1e-9) * vol
            if size == -16 or size == 16:
                data = (x * 32767).astype(np.int16)
            else:
                data = x.astype(np.float32)
            if channels >= 2:
                data = np.repeat(data[:, None], channels, axis=1)
            return pygame.sndarray.make_sound(np.ascontiguousarray(data))

        n = int(sr * 0.04)
        self.sounds["click"] = make(sweep(1400, 900, 0.04) * env(n, 0.001, 0.01), 0.25)
        n = int(sr * 0.9)
        x = sweep(110, 30, 0.9) * env(n, 0.002, 0.18) + 0.5 * rng.normal(0, 1, n) * env(n, 0.001, 0.05)
        x += 0.25 * brown(n) * np.sin(np.linspace(0, np.pi, n))
        self.sounds["launch"] = make(x, 0.7)
        n = int(sr * 3.2)
        x = brown(n) * env(n, 0.004, 0.8) + 0.8 * sweep(55, 22, 3.2) * env(n, 0.01, 1.0)
        self.sounds["boom"] = make(x, 0.9)
        n = int(sr * 0.6)
        x = sweep(140, 50, 0.6) * env(n, 0.002, 0.14) + 0.3 * brown(n) * env(n, 0.002, 0.1)
        self.sounds["thud"] = make(x, 0.6)
        n1 = int(sr * 0.22)
        x = np.concatenate([np.sin(2 * np.pi * 392 * np.arange(n1) / sr) * env(n1, 0.005, 0.12),
                            np.sin(2 * np.pi * 294 * np.arange(n1 * 2) / sr) * env(n1 * 2, 0.005, 0.2)])
        self.sounds["fail"] = make(x, 0.3)
        parts = []
        for f in (523.25, 659.25, 783.99, 1046.5):
            m = int(sr * 0.16)
            parts.append(np.sin(2 * np.pi * f * np.arange(m) / sr) * env(m, 0.004, 0.25))
        self.sounds["win"] = make(np.concatenate(parts), 0.3)

        # ---- juice --------------------------------------------------------
        def tone(f, dur, decay, harm=0.35):
            m = int(sr * dur)
            t = np.arange(m) / sr
            return (np.sin(2 * np.pi * f * t) + harm * np.sin(4 * np.pi * f * t)
                    + 0.15 * np.sin(6 * np.pi * f * t)) * env(m, 0.003, decay)

        # Trick chimes climb a major pentatonic scale: each trick in a chain
        # rings one step higher.
        penta = [0, 2, 4, 7, 9]
        for i in range(12):
            f = 523.25 * 2 ** ((12 * (i // 5) + penta[i % 5]) / 12)
            self.sounds[f"chime{i}"] = make(tone(f, 0.5, 0.18) + 0.5 * tone(f * 1.5, 0.5, 0.1, 0.1), 0.3)
        # Count-up ticks, also climbing.
        for i in range(16):
            f = 880 * 2 ** (i / 12)
            m = int(sr * 0.05)
            self.sounds[f"tick{i}"] = make(np.sin(2 * np.pi * f * np.arange(m) / sr) * env(m, 0.001, 0.012), 0.16)
        n = int(sr * 0.5)                                 # the combo breaking
        x = rng.normal(0, 1, n) * env(n, 0.001, 0.04) + 0.8 * sweep(900, 120, 0.5) * env(n, 0.002, 0.12)
        self.sounds["crack"] = make(x, 0.35)
        n = int(sr * 0.7)                                 # multiplier slamming down
        x = sweep(90, 38, 0.7) * env(n, 0.001, 0.22) + 0.6 * rng.normal(0, 1, n) * env(n, 0.0005, 0.012)
        self.sounds["slam"] = make(x, 0.7)
        # The breath before impact: swells over the whole slow motion (1.6 s,
        # PlayScene.BRACE_REAL) and cuts off just as the shot strikes.
        n = int(sr * 1.6)
        ramp = np.linspace(0, 1, n)
        throb = 0.75 + 0.25 * np.sin(2 * np.pi * np.cumsum(np.linspace(2.0, 9.0, n)) / sr)   # quickening pulse
        x = brown(n) * ramp ** 2 * throb + 0.3 * sweep(110, 820, 1.6) * ramp ** 3
        x[-int(sr * 0.03):] *= np.linspace(1, 0, int(sr * 0.03))
        self.sounds["whoosh"] = make(x, 0.45)
        n = int(sr * 0.35)                                # a gem landing in the score
        self.sounds["gem"] = make(tone(1567.98, 0.35, 0.07, 0.6), 0.12)
        # The combo pulse: two bars at 128 bpm - kick, off-beat hats, a low pad.
        beat = 60.0 / 128
        n = int(sr * beat * 8)
        x = np.zeros(n)
        t = np.arange(n) / sr
        for k in range(8):
            a = int(k * beat * sr)
            m = int(sr * 0.25)
            seg = sweep(120, 45, 0.25) * env(m, 0.001, 0.07)
            x[a:a + m] += seg[:max(0, min(m, n - a))]
            h = a + int(beat * sr / 2)
            mh = int(sr * 0.04)
            if h + mh < n:
                x[h:h + mh] += 0.25 * rng.normal(0, 1, mh) * env(mh, 0.001, 0.01)
        x += 0.18 * np.sin(2 * np.pi * 55 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * t / (beat * 8)))
        self.sounds["pulse"] = make(x, 0.5)

    def play(self, name: str, volume: float = 1.0):
        if self.enabled and name in self.sounds:
            try:
                ch = self.sounds[name].play()
                if ch is not None and volume != 1.0:
                    ch.set_volume(max(0.0, min(1.0, volume)))
            except Exception:
                pass

    def loop(self, name: str, volume: float) -> None:
        """Keep one looping sound going (the combo pulse) at this volume;
        volume 0 stops it."""
        try:
            if not self.enabled or volume <= 0.001 or name not in self.sounds:
                if self.loop_channel is not None:
                    self.loop_channel.fadeout(400)
                self.loop_channel, self.loop_name = None, ""
                return
            if self.loop_channel is None or self.loop_name != name or not self.loop_channel.get_busy():
                self.loop_channel = self.sounds[name].play(loops=-1, fade_ms=600)
                self.loop_name = name
            if self.loop_channel is not None:
                self.loop_channel.set_volume(min(1.0, volume))
        except Exception:
            self.loop_channel = None

    def _measure_gains(self):
        """Measure each track once (cached) so all of them play at the same loudness."""
        folder = os.path.dirname(os.path.abspath(__file__))
        files = [os.path.join(folder, "assets", "win.mp3")]
        music = os.path.join(folder, "assets", "music")
        if os.path.isdir(music):
            files += [os.path.join(music, f) for f in sorted(os.listdir(music))
                      if f.lower().endswith((".mp3", ".ogg", ".wav"))]
        cache_dir = os.path.join(os.path.expanduser("~"), ".planet_breaker")
        cache_file = os.path.join(cache_dir, "gains.json")
        try:
            with open(cache_file) as f:
                cache = json.load(f)
        except Exception:
            cache = {}
        changed = False
        for path in files:
            if not os.path.isfile(path):
                continue
            key = f"{os.path.basename(path)}:{os.path.getsize(path)}"
            if key not in cache:
                try:
                    a = pygame.sndarray.array(pygame.mixer.Sound(path)).astype(np.float32)
                    if a.max() > 2.0:
                        a /= 32768.0
                    db = 20 * np.log10(np.sqrt(np.mean(a * a)) + 1e-9)
                    cache[key] = float(min(4.0, 10 ** ((TARGET_DB - db) / 20)))
                except Exception:
                    cache[key] = 1.0
                changed = True
            self.gains[path] = cache[key]
        if changed:
            try:
                os.makedirs(cache_dir, exist_ok=True)
                with open(cache_file, "w") as f:
                    json.dump(cache, f)
            except Exception:
                pass

    
    def music(self, volume: float) -> None:
        """Plays tracks from assets/music in random order, fading to the given volume."""
        try:
            now = pygame.time.get_ticks() / 1000.0
            m = pygame.mixer.music
            if self.music_channel is None:
                folder = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                      "assets", "music")
                self.tracks = [os.path.join(folder, f) for f in sorted(os.listdir(folder))
                               if f.lower().endswith((".mp3", ".ogg", ".wav"))]
                self.last_track = None
                self.music_gain = 1.0
                self.music_channel = m
                self.music_level, self.music_time = volume, now

            if self.tracks and not m.get_busy():        # nothing playing: pick the next song
                choices = [t for t in self.tracks if t != self.last_track] or self.tracks
                self.last_track = random.choice(choices)
                self.music_gain = self.gains.get(self.last_track, 1.0)
                m.load(self.last_track)
                m.play()

            FADE_SECONDS = 2.0
            VOLUME_RANGE = 0.25
            step = min(now - self.music_time, 0.05) * VOLUME_RANGE / FADE_SECONDS
            self.music_time = now
            if self.music_level < volume:
                self.music_level = min(volume, self.music_level + step)
            else:
                self.music_level = max(volume, self.music_level - step)
            m.set_volume(min(1.0, self.music_level * self.music_gain) if self.enabled else 0.0)
        except Exception as exc:
            if not getattr(self, "music_error", False):
                print("MUSIC ERROR:", exc)
                self.music_error = True

    def _victory_sound(self):
        """Load assets/win.mp3 once, ahead of time, so winning has no delay."""
        if "victory" not in self.sounds:
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "win.mp3")
            self.win_path = path
            self.sounds["victory"] = pygame.mixer.Sound(path)
        return self.sounds["victory"]

    def victory(self):
        """Play the win soundtrack (or the built-in jingle if the file is missing)."""
        if not self.enabled:
            return
        try:
            self.victory_channel = self._victory_sound().play()
            if self.victory_channel is not None:
                self.victory_channel.set_volume(min(1.0, 0.4 * self.gains.get(self.win_path, 1.0)))         # 0 to 1: lower it if it is too loud
        except Exception:
            self.play("win")

    def stop_victory(self):
        ch = getattr(self, "victory_channel", None)
        if ch is not None:
            ch.fadeout(600)
            self.victory_channel = None