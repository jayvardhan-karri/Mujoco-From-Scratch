# check_site: skip   (opens a MuJoCo Studio window; run it with --seconds 10)
"""Lesson 17.5: non-blocking mode. Our own loop steps and paces the simulation;
Studio (full UI, but no StepControl) only shows it.
"""
import argparse
import time

from mujoco.studio import app as studio_app
from mujoco.studio import launch_native, viewer_protocol

import studio_mission as sm

ap = argparse.ArgumentParser()
ap.add_argument("--seconds", type=float, default=0, help="close after N seconds (0: never)")
args = ap.parse_args()

model, data = sm.load_quadrotor()
mission, pacer = sm.Mission(model, data), sm.Pacer(speed=1.0)
config = viewer_protocol.ViewerConfig(title="Studio: my own loop", width=1280, height=800,
                                      gfx="opengl_headless")
start = time.perf_counter()
with launch_native.launch(config, plugins=[studio_app.App()]) as handle:
    while handle.is_running():
        if args.seconds and time.perf_counter() - start > args.seconds:
            break
        model, data = handle.sync(model, data)      # never steps, never sleeps; ALWAYS rebind
        if data is not mission.data:                # the UI loaded another model
            mission = sm.Mission(model, data)
        for message in mission.advance(1 / 60):     # we step: one display frame of flight
            print(message)
        pacer.wait(data.time)                       # we pace: real time
print(f"window closed after {time.perf_counter() - start:.1f} s, t = {data.time:.2f} s")
