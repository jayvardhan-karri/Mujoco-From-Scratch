# check_site: skip   (opens a MuJoCo Studio window; run it with --auto --seconds 12)
"""Chapter 17 summary, exercise 2: a "Gust!" button in Studio that pushes the hovering drone.

The button lives in a ViewerPlugin (viewer thread); the push is applied by a
SimPlugin (simulation thread). They talk through our own Event class, sent
with self.viewer.send_to_sim(). --auto presses the button once, after 4 s.
"""
import argparse
import dataclasses
import time

import numpy as np
from mujoco.studio import app as studio_app
from mujoco.studio import launch_native, messages, plugin, viewer_protocol
from mujoco.studio.dear_imgui import dear_imgui as imgui

import studio_mission as sm

HOVER = np.array([0.0, 0.0, 1.5])


@dataclasses.dataclass(frozen=True)
class GustEvent(messages.Event):
    force: float = 3.0          # [N] along world x
    duration: float = 0.5       # [s]


class GustButton(plugin.ViewerPlugin):
    def __init__(self, auto_after=0.0):
        self.auto_after, self.start = auto_after, time.perf_counter()

    @messages.handler
    def on_build_gui(self, _: messages.BuildGuiEvent) -> None:
        imgui.Begin("Wind")
        if imgui.Button("Gust! (3 N for 0.5 s)"):
            self.viewer.send_to_sim(GustEvent())
        imgui.End()
        if self.auto_after and time.perf_counter() - self.start > self.auto_after:
            self.auto_after = 0.0
            self.viewer.send_to_sim(GustEvent())


class HoverInGusts(plugin.SimPlugin):
    def __init__(self, seconds=0.0):
        self.seconds, self.start = seconds, time.perf_counter()
        self.gust_end, self.force, self.worst, self.recovered = -1.0, 0.0, 0.0, True

    @messages.handler
    def on_post_model(self, event: messages.PostModelEvent) -> None:
        self.pilot, self.next_control = sm.ql.FlightController(event.model), 0.0
        self.quad = event.model.body("quad").id

    @messages.handler
    def on_gust(self, event: GustEvent) -> None:
        t = self.handle.data.time
        self.gust_end, self.force, self.worst, self.recovered = t + event.duration, event.force, 0.0, False
        print(f"t = {t:5.2f} s  gust: {event.force:.0f} N for {event.duration} s")

    @messages.handler
    def on_pre_step(self, event: messages.PreStepEvent) -> None:
        d = event.data
        if self.seconds and time.perf_counter() - self.start > self.seconds:
            self.handle.close()
            return
        d.xfrc_applied[self.quad, 0] = self.force if d.time < self.gust_end else 0.0
        if d.time < self.next_control:
            return
        self.next_control = d.time + self.pilot.dt
        s = sm.ql.read_state(d)
        d.ctrl[:] = self.pilot.update(s, HOVER)
        error = np.linalg.norm(s["pos"] - HOVER)
        self.worst = max(self.worst, error)
        if not self.recovered and d.time > self.gust_end and error < 0.05:
            self.recovered = True
            print(f"t = {d.time:5.2f} s  back within 5 cm (pushed up to {self.worst:.2f} m away)")


ap = argparse.ArgumentParser()
ap.add_argument("--seconds", type=float, default=0, help="close after N seconds (0: never)")
ap.add_argument("--auto", action="store_true", help="press the button once, after 4 s")
args = ap.parse_args()
model, data = sm.load_quadrotor()
data.qpos[:3] = HOVER
config = viewer_protocol.ViewerConfig(title="Gusts", width=1280, height=800, gfx="opengl_headless")
launch_native.run(config, model=model, data=data,
                  plugins=[studio_app.App(), *studio_app.SIM_PLUGINS,
                           GustButton(4.0 if args.auto else 0.0), HoverInGusts(args.seconds)])
