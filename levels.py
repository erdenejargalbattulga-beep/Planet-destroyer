"""The nine targets and their star thresholds.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from physics import DAY, JUPITER, MARS, MERCURY, MOON, NEPTUNE, PLUTO, SATURN, URANUS, VENUS, YEAR


# =============================================================================
# Levels
# =============================================================================

@dataclass(frozen=True)
class Level:
    target: int
    blurb: str
    speed: float          # suggested launch speed [m/s]
    horizon: float        # how far ahead the targeting computer looks [s]
    stars: Tuple[int, int]  # scores for 2 and 3 stars (1 star = any win).  Generous on purpose:
                            # "par" is the targeting computer's own shot winning first time
                            # (win + its efficiency + 4 spare shots); 3 stars ~ 85% of par,
                            # 2 stars ~ 62% (about any win with a shot or two to spare).


# Easiest first.  Measured by firing 720 shots from Earth at each level's
# suggested speed: the share of directions that hit the target (how forgiving
# the aim is) was Moon 9.4%, Venus 5.3%, Mars 3.2%, Mercury 2.2%, Jupiter 1.5%,
# Uranus 1.4%, Saturn 1.2%, Neptune 1.1%, Pluto 1.0%; ties go to the shorter trip.
LEVELS: List[Level] = [
    Level(MOON, "Our neighbour, 384,000 km out. From Earth it looks big - but a heavy "
                "slug has to fight Earth's gravity the whole way.", 12.0e3, 120 * DAY, (1475, 2000)),
    Level(VENUS, "Earth's twin, and our closest neighbour: a big, easy target. Breaking "
                 "it takes a planet-sized slug.", 20.0e3, 2.0 * YEAR, (1400, 1900)),
    Level(MARS, "The classic transfer. A launch window opens every 26 months - "
                "and one is open right now.", 13.0e3, 3.0 * YEAR, (1600, 2200)),
    Level(MERCURY, "Fall toward the Sun and let it speed your shot up. Small, fast "
                   "and hard to catch.", 16.0e3, 2.0 * YEAR, (1850, 2550)),
    Level(JUPITER, "The king: 10,000 times harder to break than Earth - but its gravity "
                   "pulls everything in at twice Earth's orbital speed.", 250.0e3, 6.0 * YEAR, (1625, 2225)),
    Level(SATURN, "Light for its size - a gas giant you could float in water. "
                      "Still a fortress.", 250.0e3, 10.0 * YEAR, (1600, 2175)),
    Level(URANUS, "An ice giant 19 AU away. A long trip unless you launch close.",
          250.0e3, 15.0 * YEAR, (1625, 2225)),
    Level(NEPTUNE, "The last giant, 30 AU out. Light takes four hours to get there.",
          250.0e3, 20.0 * YEAR, (1575, 2175)),
    Level(PLUTO, "A 1,200 km ball of ice 34 AU away. Easy to break - if you can "
                 "hit it.", 120.0e3, 25.0 * YEAR, (1500, 2075)),
]

SHOTS_PER_LEVEL = 5
MISS_ENERGY_SHARE = 0.0             # a shot that never touches the target costs nothing
HIT_ENERGY_SHARE = 0.5              # a softening-up hit counts half its energy against your score
SPEED_RANGE = (0.1e3, 1000.0e3)       # m/s
PREVIEW_FRACTION = 0.6                # the tracking line covers this much of the way
MASS_RANGE = (1e10, 1e28)             # kg
MAX_WAIT = 20 * YEAR                  # how far past the earliest date you may launch
COMPUTE_BUDGET = 0.007                # seconds of physics per frame (keeps 60+ fps)
PLANNER_BUDGET = 0.011                # while the targeting computer runs
FPS = 120


def stars_for(level: Level, score: int) -> int:
    if score <= 0:
        return 0
    return 1 + (score >= level.stars[0]) + (score >= level.stars[1])