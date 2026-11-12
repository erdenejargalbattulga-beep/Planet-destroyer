"""The Scene base class every screen derives from.
"""
from __future__ import annotations


# =============================================================================
# Scenes
# =============================================================================

class Scene:
    def __init__(self, app):
        self.app = app

    def layout(self):
        pass

    def handle(self, ev):
        pass

    def update(self, dt: float):
        pass

    def draw(self, surf):
        pass
