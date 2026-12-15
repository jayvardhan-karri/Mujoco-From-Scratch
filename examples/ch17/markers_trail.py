"""Live markers in the passive viewer via user_scn: planned path, trail, target, velocity, thrust.

Run:  python markers_trail.py [--seconds 25]
"""
import argparse
import collections
import time

import mujoco
import mujoco.viewer
import numpy as np

import dronescene as ds

GEOM = mujoco.mjtGeom


def add_sphere(scn, pos, radius, rgba):
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, GEOM.mjGEOM_SPHERE, [radius, 0, 0], pos, np.eye(3).flatten(), rgba)
    scn.ngeom += 1


def add_link(scn, a, b, width, rgba, kind=GEOM.mjGEOM_LINE):
    """A line (width in pixels) or an arrow/capsule (width in metres) from a to b."""
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, kind, np.zeros(3), np.zeros(3), np.zeros(9), rgba)
    mujoco.mjv_connector(g, kind, width, a, b)
    scn.ngeom += 1


parser = argparse.ArgumentParser()
parser.add_argument("--seconds", type=float, default=25.0)
args = parser.parse_args()

model, data = ds.load_world()
pilot = ds.Autopilot(model)
quad = model.body("quad").id
rotors = [model.site(f"rotor{i}").id for i in range(1, 5)]
plan = [ds.eight(t)[0] for t in np.linspace(3, 15, 121)]       # one full lap, computed once
trail = collections.deque(maxlen=120)                            # the last ~6 s at ~20 Hz

with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
    with viewer.lock():
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.lookat[:] = 9.0, -45.0, [0, 0, 1]
    start = time.time()
    while viewer.is_running() and time.time() - start < args.seconds:
        tic = time.time()
        pilot.step(model, data)
        if round(data.time / 0.004) % 12 == 0:                   # every 0.048 s
            trail.append(data.xpos[quad].copy())

        scn = viewer.user_scn
        scn.ngeom = 0                                            # redraw everything each frame
        for a, b in zip(plan[:-1], plan[1:]):
            add_link(scn, a, b, 2, [1, 1, 1, 0.35])              # planned path: faint white
        for i, (a, b) in enumerate(zip(list(trail)[:-1], list(trail)[1:])):
            add_link(scn, a, b, 4, [1, 0.8, 0.1, (i + 1) / len(trail)])   # trail fades out
        add_sphere(scn, pilot.target, 0.06, [0.2, 1, 0.3, 0.5])  # where it should be now
        pos, vel = data.xpos[quad], data.sensor("linvel").data   # world-frame velocity
        add_link(scn, pos, pos + 0.5 * vel, 0.012, [0.2, 0.6, 1, 1], GEOM.mjGEOM_ARROW)
        z_axis = data.xmat[quad].reshape(3, 3)[:, 2]
        for site, thrust in zip(rotors, data.actuator_force):
            p = data.site_xpos[site]
            add_link(scn, p, p + 0.04 * thrust * z_axis, 0.006, [1, 0.3, 0.2, 1], GEOM.mjGEOM_ARROW)
        viewer.sync()
        time.sleep(max(0.0, 0.004 - (time.time() - tic)))
ds.wait_for_viewer()
print(f"drew {scn.ngeom} marker geoms per frame (capacity {scn.maxgeom})")
