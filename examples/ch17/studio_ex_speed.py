# check_site: skip   (opens a MuJoCo Studio window; run it with --seconds 8)
"""Lesson 17.5 exercise: studio_own_loop.py with a --speed option (0.5 = slow motion)."""
import argparse
import time

from mujoco.studio import app as studio_app
from mujoco.studio import launch_native, viewer_protocol

import studio_mission as sm

ap = argparse.ArgumentParser()
ap.add_argument("--seconds", type=float, default=0, help="close after N seconds (0: never)")
ap.add_argument("--speed", type=float, default=1.0, help="simulated seconds per wall second")
args = ap.parse_args()

model, data = sm.load_quadrotor()
mission, pacer = sm.Mission(model, data), sm.Pacer(speed=args.speed)
config = viewer_protocol.ViewerConfig(title=f"Studio at {args.speed:g}x", gfx="opengl_headless")
start = time.perf_counter()
with launch_native.launch(config, plugins=[studio_app.App()]) as handle:
    while handle.is_running() and not (args.seconds and time.perf_counter() - start > args.seconds):
        model, data = handle.sync(model, data)
        if data is not mission.data:
            mission = sm.Mission(model, data)
        mission.advance(args.speed / 60)       # keep ~60 syncs per wall second at any speed
        pacer.wait(data.time)
wall = time.perf_counter() - start
print(f"simulated {data.time:.1f} s in {wall:.1f} s of wall time: {data.time / wall:.2f} x real time")
