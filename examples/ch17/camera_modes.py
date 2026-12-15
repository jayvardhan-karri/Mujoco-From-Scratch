"""Drive the viewer camera from code: a smooth free orbit, tracking, and two XML cameras.

The mode changes by itself every 4 s; keys 6 / 7 / 8 / 9 pick one and stop the cycling.
Run:  python camera_modes.py [--seconds 24]
"""
import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

import dronescene as ds

MODES = ["orbit", "tracking", "fpv", "chase"]
KEY_TO_MODE = {54: "orbit", 55: "tracking", 56: "fpv", 57: "chase"}   # keys 6 7 8 9
choice = {"mode": None}                    # set by the key callback, read by the loop

parser = argparse.ArgumentParser()
parser.add_argument("--seconds", type=float, default=24.0)
args = parser.parse_args()

model, data = ds.load_world()
pilot = ds.Autopilot(model)
quad = model.body("quad").id


def place_camera(cam, mode, t):
    """Write one frame's camera settings. Call with the viewer lock held."""
    if mode == "orbit":                    # free camera, every number chosen by us
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = 0.9 * cam.lookat + 0.1 * data.xpos[quad]   # smooth follow
        cam.distance, cam.elevation, cam.azimuth = 6.0, -25.0, 15.0 * t   # 15 deg/s
    elif mode == "tracking":               # the viewer keeps the drone centred
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = quad
    else:                                  # a camera defined in quadrotor.xml
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = model.camera(mode).id


with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False,
                                  key_callback=lambda k: choice.update(mode=KEY_TO_MODE.get(k, choice["mode"]))
                                  ) as viewer:
    viewer.cam.lookat[:] = data.xpos[quad]
    start, last = time.time(), None
    while viewer.is_running() and time.time() - start < args.seconds:
        tic = time.time()
        pilot.step(model, data)
        mode = choice["mode"] or MODES[int(data.time // 4) % len(MODES)]
        if mode != last:
            print(f"t = {data.time:5.2f} s  camera -> {mode}")
            last = mode
        with viewer.lock():
            place_camera(viewer.cam, mode, data.time)
        viewer.sync()
        time.sleep(max(0.0, 0.004 - (time.time() - tic)))
ds.wait_for_viewer()
print("final camera:", mujoco.mjtCamera(viewer.cam.type).name, np.round(viewer.cam.lookat, 2))
