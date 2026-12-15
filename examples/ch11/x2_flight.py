"""Fly the Menagerie Skydio X2 with our own FlightController (mixer built from its XML)."""
from pathlib import Path

import mediapy
import mujoco
import numpy as np

import plotstyle
import quadlib as ql

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"
model, data = ql.load_quadrotor(MENAGERIE / "skydio_x2" / "scene.xml", keyframe="hover")

np.set_printoptions(precision=4, suppress=True)
print("X2 allocation matrix (rows T, tau_x, tau_y, tau_z):")
print(ql.allocation_matrix(model, body="x2"))

# the X2 steps physics at 100 Hz, so we run the controller every step
ctrl = ql.FlightController(model, body="x2", dt=model.opt.timestep)
route = [(0, 0, 1.0), (1, 0, 1.0), (1, 1, 1.5), (0, 1, 1.5), (0, 0, 1.0)]  # 2 s per point

renderer = mujoco.Renderer(model, height=360, width=640)
frames, max_err = [], 0.0
while data.time < 2.0 * len(route) + 1.0:
    s = ql.state_from_freejoint(data)          # X2 has no position sensor
    target = np.array(route[min(int(data.time / 2.0), len(route) - 1)])
    data.ctrl[:] = ctrl.update(s, target)
    mujoco.mj_step(model, data)
    if data.time > 1.0 and data.time % 2.0 > 1.5:   # error late in each 2 s window
        max_err = max(max_err, np.linalg.norm(s["pos"] - target))
    if len(frames) < data.time * 30:
        renderer.update_scene(data, camera="track")
        frames.append(renderer.render())

print(f"final position {data.qpos[:3].round(3)}, max error near each target {max_err*100:.1f} cm")
print(f"motor thrusts now {data.ctrl.round(3)} N (keyframe hover: 3.2496 N)")
mediapy.write_video(plotstyle.IMG / "x2_flight.mp4", frames, fps=30)
mediapy.write_image(plotstyle.IMG / "x2_flight_poster.png", frames[90])
