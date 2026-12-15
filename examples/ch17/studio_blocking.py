# check_site: skip   (opens a MuJoCo Studio window; run it with --seconds 10)
"""Lesson 17.5: blocking mode. Studio's loop steps and paces the physics; our
autopilot is a SimPlugin that sets the rotor thrusts before every step.

Try it: double-click the drone, then Ctrl + right-drag to pull it away; the
autopilot brings it back. Space pauses, Backspace resets (it takes off again).
"""
import argparse
import time

from mujoco.studio import app as studio_app
from mujoco.studio import launch_native, messages, plugin, viewer_protocol

import studio_mission as sm


class Autopilot(plugin.SimPlugin):
    """Runs on the simulation thread, inside Studio's own loop."""

    def __init__(self, seconds=0.0):
        self.seconds, self.start = seconds, time.perf_counter()
        self.mission, self.next_control = None, 0.0

    @messages.handler
    def on_post_model(self, event: messages.PostModelEvent) -> None:
        self.mission, self.next_control = sm.Mission(event.model, event.data), 0.0

    @messages.handler
    def on_reset(self, event: messages.ResetEvent) -> None:
        self.on_post_model(messages.PostModelEvent(model=self.handle.model, data=self.handle.data))

    @messages.handler
    def on_pre_step(self, event: messages.PreStepEvent) -> None:
        if self.seconds and time.perf_counter() - self.start > self.seconds:
            self.handle.close()                        # ends launch_native.run()
            return
        if event.data.time >= self.next_control:       # 250 Hz, however often Studio calls us
            message = self.mission.control()
            if message:
                print(message)
            self.next_control = event.data.time + self.mission.dt


ap = argparse.ArgumentParser()
ap.add_argument("--seconds", type=float, default=0, help="close after N seconds (0: never)")
args = ap.parse_args()
model, data = sm.load_quadrotor()
config = viewer_protocol.ViewerConfig(title="Studio: blocking mode", width=1280, height=800,
                                      gfx="opengl_headless")
launch_native.run(config, model=model, data=data,
                  plugins=[studio_app.App(), *studio_app.SIM_PLUGINS, Autopilot(args.seconds)])
print(f"Studio closed at t = {data.time:.2f} s")
