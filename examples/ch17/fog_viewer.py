"""Fly the fog corridor in the classic passive viewer, fog switched on from code.

Run:  python fog_viewer.py [--seconds 15]     (in the window, G toggles fog, / toggles haze)
"""
import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer

import dronescene as ds

parser = argparse.ArgumentParser()
parser.add_argument("--seconds", type=float, default=15.0)
args = parser.parse_args()

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "fog_corridor.xml"))
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("hover").id)
ctrl = ds.ql.FlightController(model, dt=0.004)

with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
    viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_FOG] = True          # copied on the next sync()
    viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False  # see lesson 17.4
    with viewer.lock():
        viewer.cam.type, viewer.cam.fixedcamid = mujoco.mjtCamera.mjCAMERA_FIXED, model.camera("chase").id
    start = time.time()
    while viewer.is_running() and time.time() - start < args.seconds:
        tic = time.time()
        pos, vel, acc = ds.ql.min_jerk([0, 0, 1], [27, 0, 1.5], 13.0, data.time)
        data.ctrl[:] = ctrl.update(ds.ql.read_state(data), pos, vel, acc)
        mujoco.mj_step(model, data, 2)
        viewer.sync()
        time.sleep(max(0.0, 0.004 - (time.time() - tic)))
ds.wait_for_viewer()
print(f"fog flag after the run: {viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_FOG]}, "
      f"drone at x = {data.qpos[0]:.1f} m")
