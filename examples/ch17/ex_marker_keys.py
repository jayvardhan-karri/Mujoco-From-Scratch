"""Exercise 17.2: Home drops a pin where the drone is, Insert shows/hides the trail.

Run:  python ex_marker_keys.py [--seconds 30]
"""
import argparse
import collections
import queue
import time

import mujoco
import mujoco.viewer
import numpy as np

import dronescene as ds

KEYMAP = {268: "pin", 260: "trail"}            # Home, Insert
actions = queue.SimpleQueue()

parser = argparse.ArgumentParser()
parser.add_argument("--seconds", type=float, default=30.0)
args = parser.parse_args()

model, data = ds.load_world()
pilot = ds.Autopilot(model)
quad = model.body("quad").id
pins, trail, show_trail = [], collections.deque(maxlen=150), True


def add(scn, kind, size, pos, rgba):
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], kind, size, pos, np.eye(3).flatten(), rgba)
    scn.ngeom += 1


with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False,
                                  key_callback=lambda k: actions.put(KEYMAP.get(k))) as viewer:
    start = time.time()
    while viewer.is_running() and time.time() - start < args.seconds:
        tic = time.time()
        while not actions.empty():
            action = actions.get()
            if action == "pin":
                pins.append(data.xpos[quad].copy())
                print(f"t = {data.time:5.2f} s: pin {len(pins)} at {pins[-1].round(2)}")
            elif action == "trail":
                show_trail = not show_trail
                print(f"t = {data.time:5.2f} s: trail {'on' if show_trail else 'off'}")
        pilot.step(model, data)
        if round(data.time / 0.004) % 10 == 0:
            trail.append(data.xpos[quad].copy())
        scn = viewer.user_scn
        scn.ngeom = 0
        for p in pins:                                                 # pins: a ball on a stick
            add(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.05, 0, 0], p, [1, 0.2, 0.2, 1])
            add(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.005, p[2] / 2, 0], [p[0], p[1], p[2] / 2],
                [0.9, 0.9, 0.9, 1])
        if show_trail:
            for p in trail:
                add(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.012, 0, 0], p, [1, 0.8, 0.1, 0.8])
        viewer.sync()
        time.sleep(max(0.0, 0.004 - (time.time() - tic)))
ds.wait_for_viewer()
print(f"{len(pins)} pins, {scn.ngeom} marker geoms in the last frame")
