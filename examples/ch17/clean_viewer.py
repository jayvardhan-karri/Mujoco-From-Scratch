"""A clean classic viewer: no side panels, chosen visual flags, a tracking camera.

Run:  python clean_viewer.py [--seconds 20]   (the window closes by itself)
"""
import argparse
import time

import mujoco
import mujoco.viewer

import dronescene as ds

parser = argparse.ArgumentParser()
parser.add_argument("--seconds", type=float, default=20.0, help="close the window after this long")
args = parser.parse_args()

model, data = ds.load_world()
pilot = ds.Autopilot(model)
model.vis.scale.framelength, model.vis.scale.framewidth = 0.8, 0.05   # slimmer axes

with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
    with viewer.lock():                       # cam and opt are shared with the viewer thread
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = model.body("quad").id
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 3.0, -20.0, -120.0
        viewer.opt.sitegroup[5] = True                       # rotor, IMU and range sites
        viewer.opt.frame = mujoco.mjtFrame.mjFRAME_BODY       # x/y/z axes of each body
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = True   # the yellow ray

    start = time.time()
    while viewer.is_running() and time.time() - start < args.seconds:
        tic = time.time()
        pilot.step(model, data)              # 4 ms of flight (2 physics steps)
        viewer.sync()
        time.sleep(max(0.0, 0.004 - (time.time() - tic)))

ds.wait_for_viewer()                         # let the window close fully before Python exits
print(f"closed after {time.time() - start:.1f} s wall time, {data.time:.1f} s sim time")
