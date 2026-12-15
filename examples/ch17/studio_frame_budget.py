# check_site: skip   (opens a MuJoCo Studio window for a few seconds)
"""Lesson 17.6: what slow viewer-thread code costs. Measures the viewer's frame rate.

    .venv\\Scripts\\python.exe examples\\ch17\\studio_frame_budget.py --work-ms 0
    .venv\\Scripts\\python.exe examples\\ch17\\studio_frame_budget.py --work-ms 40
"""
import argparse
import time

from mujoco.studio import launch_native, messages, plugin, viewer_protocol

import studio_mission as sm


class SlowPlugin(plugin.ViewerPlugin):
    """Burns `work_ms` of pure-Python CPU time in every UpdateEvent, and counts frames."""

    def __init__(self, work_ms):
        self.work_s, self.frames = work_ms / 1000, 0

    @messages.handler
    def on_update(self, _: messages.UpdateEvent) -> None:
        self.frames += 1
        end = time.perf_counter() + self.work_s
        while time.perf_counter() < end:      # stands for "heavy work": geometry, I/O, ...
            pass


ap = argparse.ArgumentParser()
ap.add_argument("--work-ms", type=float, default=0.0)
ap.add_argument("--seconds", type=float, default=6.0)
args = ap.parse_args()
model, data = sm.load_quadrotor()
mission, pacer, slow = sm.Mission(model, data), sm.Pacer(), SlowPlugin(args.work_ms)
config = viewer_protocol.ViewerConfig(title="Frame budget", width=960, height=540, gfx="opengl_headless")
with launch_native.launch(config, plugins=[slow]) as handle:
    model, data = handle.sync(model, data)
    time.sleep(1.0)                                  # let the window open before measuring
    frames0, start, sim0 = slow.frames, time.perf_counter(), data.time
    while handle.is_running() and time.perf_counter() - start < args.seconds:
        mission.advance(1 / 60)
        pacer.wait(data.time)
        model, data = handle.sync(model, data)
    wall = time.perf_counter() - start
print(f"{args.work_ms:.0f} ms of work per frame: viewer {(slow.frames - frames0) / wall:5.1f} frames/s, "
      f"simulation {(data.time - sim0) / wall:.2f} x real time")
