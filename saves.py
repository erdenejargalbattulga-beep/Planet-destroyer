"""Best scores and settings, kept in ~/.planet_breaker/save.json.
"""
from __future__ import annotations

import json
import os
import uuid
from typing import Dict

from physics import BODIES
from levels import LEVELS, Level, stars_for


# =============================================================================
# Saving
# =============================================================================

SAVE_DIR = os.path.join(os.path.expanduser("~"), ".planet_breaker")
SAVE_FILE = os.path.join(SAVE_DIR, "save.json")


def _clean_endless(raw) -> Dict[str, int]:
    try:
        return {"sectors": max(0, int(raw.get("sectors", 0))), "score": max(0, int(raw.get("score", 0)))}
    except Exception:
        return {"sectors": 0, "score": 0}


class SaveData:
    def __init__(self):
        self.profiles = []
        self.active_profile_id = None
        self.sound = True
        self.load()

    # -----------------------------------------------------------
    # Active profile
    # -----------------------------------------------------------

    @property
    def active_profile(self):
        for profile in self.profiles:
            if profile["id"] == self.active_profile_id:
                return profile
        return None

    @property
    def best(self):
        profile = self.active_profile
        if profile is None:
            return {}
        return profile["best"]

    @property
    def moon_tutorial_completed(self):
        profile = self.active_profile
        if profile is None:
            return False
        return profile["moon_tutorial_completed"]

    @property
    def last_level_index(self):
        profile = self.active_profile
        if profile is None:
            return 0

        index = profile.get("last_level_index", 0)
        return max(0, min(int(index), len(LEVELS) - 1))

    @last_level_index.setter
    def last_level_index(self, value):
        profile = self.active_profile
        if profile is not None:
            profile["last_level_index"] = int(value)
            self.save()

    # -----------------------------------------------------------
    # Loading and saving
    # -----------------------------------------------------------

    def load(self):
        try:
            with open(SAVE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)

            self.sound = bool(data.get("sound", True))

            # New save format: multiple profiles
            if "profiles" in data:
                for item in data.get("profiles", []):
                    if not isinstance(item, dict):
                        continue

                    raw_best = item.get("best", {})
                    if not isinstance(raw_best, dict):
                        raw_best = {}

                    profile = {
                        "id": str(item.get("id") or uuid.uuid4().hex),
                        "name": str(item.get("name") or "Player"),
                        "best": {
                            str(k): int(v)
                            for k, v in raw_best.items()
                        },
                        "moon_tutorial_completed": bool(
                            item.get("moon_tutorial_completed", False)
                        ),
                        "last_level_index": int(
                            item.get("last_level_index", 0)
                        ),
                        "endless_best": _clean_endless(item.get("endless_best")
                        ),                        
                        "hints": dict(item.get("hints", {})) if isinstance(item.get("hints", {}), dict) else {},
                    }

                    self.profiles.append(profile)

                self.active_profile_id = data.get("active_profile_id")

            # Old save format: migrate the existing single-player save
            else:
                old_best = {
                    str(k): int(v)
                    for k, v in data.get("best", {}).items()
                }

                profile = {
                    "id": uuid.uuid4().hex,
                    "name": "Player 1",
                    "best": old_best,
                    "moon_tutorial_completed": bool(
                        data.get("moon_tutorial_completed", False)
                    ),
                    "last_level_index": 0
                }

                self.profiles.append(profile)
                self.active_profile_id = profile["id"]

            # Make sure the selected profile actually exists
            if not any(
                p["id"] == self.active_profile_id
                for p in self.profiles
            ):
                self.active_profile_id = None

        except FileNotFoundError:
            pass
        except Exception as exc:
            print("Could not load save file:", exc)

    def save(self):
        try:
            os.makedirs(SAVE_DIR, exist_ok=True)

            tmp = SAVE_FILE + ".tmp"

            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({
                    "version": 2,
                    "sound": self.sound,
                    "active_profile_id": self.active_profile_id,
                    "profiles": self.profiles
                }, f, indent=2)

            os.replace(tmp, SAVE_FILE)

        except Exception as exc:
            print("Could not save game:", exc)

    # -----------------------------------------------------------
    # Profile management
    # -----------------------------------------------------------

    def create_profile(self, name):
        name = name.strip()

        if not name:
            return "Please enter a name."

        if len(name) > 20:
            return "Name must be 20 characters or less."

        for profile in self.profiles:
            if profile["name"].casefold() == name.casefold():
                return "This player name already exists."

        profile = {
            "id": uuid.uuid4().hex,
            "name": name,
            "best": {},
            "moon_tutorial_completed": False,
            "last_level_index": 0,
            "endless_best": _clean_endless(None)
        }

        self.profiles.append(profile)
        self.active_profile_id = profile["id"]
        self.save()

        return None

    def select_profile(self, profile_id):
        for profile in self.profiles:
            if profile["id"] == profile_id:
                self.active_profile_id = profile_id
                self.save()
                return True

        return False

    def delete_profile(self, profile_id):
        self.profiles = [p for p in self.profiles if p["id"] != profile_id]
        if self.active_profile_id == profile_id:
            self.active_profile_id = self.profiles[0]["id"] if self.profiles else None
        self.save()

    # -----------------------------------------------------------
    # Scores and stars
    # -----------------------------------------------------------

    def record(self, level: Level, score: int) -> bool:
        profile = self.active_profile

        if profile is None:
            return False

        name = BODIES[level.target].name

        if score > profile["best"].get(name, 0):
            profile["best"][name] = score
            self.save()
            return True

        return False

    @property
    def endless_best(self) -> Dict[str, int]:
        """Best endless run: sectors cleared, and its points."""
        profile = self.active_profile
        if profile is None:
            return _clean_endless(None)
        return profile.setdefault("endless_best", _clean_endless(None))

    def record_endless(self, sectors: int, score: int) -> bool:
        """Keep the best run (more sectors wins; points break ties)."""
        profile = self.active_profile
        if profile is None:
            return False
        best = self.endless_best
        if (sectors, score) > (best["sectors"], best["score"]):
            profile["endless_best"] = {"sectors": int(sectors), "score": int(score)}
            self.save()
            return True
        return False

    def complete_moon_tutorial(self):
        profile = self.active_profile

        if profile is not None:
            profile["moon_tutorial_completed"] = True
            self.save()

    def hint_seen(self, name):
        profile = self.active_profile
        return bool(profile and profile.get("hints", {}).get(name))

    def mark_hint(self, name):
        profile = self.active_profile
        if profile is not None and not profile.setdefault("hints", {}).get(name):
            profile["hints"][name] = True
            self.save()

    def profile_total_stars(self, profile):
        return sum(
            stars_for(
                lv,
                profile["best"].get(BODIES[lv.target].name, 0)
            )
            for lv in LEVELS
        )

    def profile_best_score(self, profile):
        return sum(
            profile["best"].get(BODIES[lv.target].name, 0)
            for lv in LEVELS
        )

    def total_stars(self) -> int:
        profile = self.active_profile

        if profile is None:
            return 0

        return self.profile_total_stars(profile)
