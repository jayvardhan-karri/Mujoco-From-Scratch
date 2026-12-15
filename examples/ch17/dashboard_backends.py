"""dashboard_backends.py - lesson 17.9: the one small interface every viewer backend has.

A backend shows the simulation plus our overlay (follow camera, markers, status
panel, onboard camera). The simulation loop only ever calls these four methods:

    view.alive()                     -> False once the user closed the viewer
    view.show(frame)                 the newest studio_overlay.OverlayFrame
    model, data = view.sync(model, data)   push the state to the screen; rebind
    view.close()
"""
from typing import Protocol

import mujoco


class Dashboard(Protocol):
    def alive(self) -> bool: ...
    def show(self, frame) -> None: ...
    def sync(self, model: mujoco.MjModel, data: mujoco.MjData) -> tuple: ...
    def close(self) -> None: ...


KINDS = ("classic", "studio", "studio-web")


def make_backend(kind, model, data, title="Drone dashboard") -> Dashboard:
    """Factory. Imports only what the chosen backend needs."""
    if kind == "classic":
        from dashboard_classic import ClassicDashboard
        return ClassicDashboard(model, data, title)
    if kind in ("studio", "studio-web"):
        from dashboard_studio import StudioDashboard
        return StudioDashboard(model, data, title, web=kind == "studio-web")
    raise ValueError(f"unknown viewer {kind!r}, expected one of {KINDS}")
