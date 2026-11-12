"""Sound effects, synthesised at start-up (no audio files).
"""
from __future__ import annotations


import numpy as np
import pygame


# =============================================================================
# Sound (synthesised, optional)
# =============================================================================

class Sounds:
    """A few procedurally generated effects.  Silently does nothing if the
    audio device is unavailable."""

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.sounds = {}
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(44100, -16, 2, 512)
            freq, size, channels = pygame.mixer.get_init()
            self._build(freq, size, channels)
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

    def play(self, name: str):
        if self.enabled and name in self.sounds:
            try:
                self.sounds[name].play()
            except Exception:
                pass
