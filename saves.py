"""Best scores and settings, kept in ~/.planet_breaker/save.json.
"""
from __future__ import annotations

import json
import os
from typing import Dict

from physics import BODIES
from levels import LEVELS, Level, stars_for


# =============================================================================
# Saving
# =============================================================================

SAVE_DIR = os.path.join(os.path.expanduser("~"), ".planet_breaker")
SAVE_FILE = os.path.join(SAVE_DIR, "save.json")


class SaveData:
    def __init__(self):
        self.best: Dict[str, int] = {}
        self.sound = True
        self.moon_tutorial_completed=False
        self.load()

    def load(self):
        try:
            with open(SAVE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.best = {str(k): int(v) for k, v in data.get("best", {}).items()}
            self.sound = bool(data.get("sound", True))
            self.moon_tutorial_completed = bool(
            data.get("moon_tutorial_completed", False)
                )
        except Exception:
            pass

    def save(self):
        try:
            os.makedirs(SAVE_DIR, exist_ok=True)
            tmp = SAVE_FILE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({
                    "version": 1,
                    "best": self.best,
                    "sound": self.sound,
                    "moon_tutorial_completed": self.moon_tutorial_completed
                    }, f, indent=1)
            os.replace(tmp, SAVE_FILE)
        except Exception:
            pass

    def record(self, level: Level, score: int) -> bool:
        name = BODIES[level.target].name
        if score > self.best.get(name, 0):
            self.best[name] = score
            self.save()
            return True
        return False

    def complete_moon_tutorial(self):
        self.moon_tutorial_completed = True
        self.save()

    def total_stars(self) -> int:
        return sum(stars_for(lv, self.best.get(BODIES[lv.target].name, 0)) for lv in LEVELS)