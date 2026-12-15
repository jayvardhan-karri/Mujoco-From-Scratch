"""Grasp a long bar 6 cm off-centre: does it swing around the fingers? condim and cone matter."""
from pathlib import Path

import imageio
import mujoco
import numpy as np

from grasp_lab import CLOSED, OPEN, make_scene, move_ee

CASES = [  # (condim, torsional friction, elliptic cone + impratio 10)
    (3, 0.0, False), (4, 0.01, False), (4, 0.03, False), (3, 0.0, True), (4, 0.03, True)]

images = []
for condim, torsion, elliptic in CASES:
    model, data = make_scene(size=(0.12, 0.02, 0.02), pos=(0.56, 0.0), mass=0.2,
                             condim=condim, torsion=torsion, priority=1, elliptic=elliptic,
                             gripper_kp=1000)
    move_ee(model, data, [0.5, 0, 0.15], OPEN)
    move_ee(model, data, [0.5, 0, 0.02], OPEN)                     # 6 cm from the bar's centre
    move_ee(model, data, [0.5, 0, 0.02], CLOSED, duration=0.2, settle=0.8)
    move_ee(model, data, [0.5, 0, 0.25], CLOSED)
    x_axis = data.body("object").xmat.reshape(3, 3)[:, 0]          # the bar's long axis
    tilt = np.degrees(np.arcsin(abs(x_axis[2])))
    print(f"condim {condim}, torsion {torsion:4.2f}, "
          f"{'elliptic ' if elliptic else 'pyramidal'}: bar tilted {tilt:5.1f} deg")
    if (condim, torsion, elliptic) in (CASES[0], CASES[-1]):     # picture of worst and best
        cam = mujoco.MjvCamera()
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [0.55, 0, 0.2], 0.8, 90, -5
        with mujoco.Renderer(model, height=300, width=320) as renderer:
            renderer.update_scene(data, camera=cam)
            images.append(renderer.render())
imageio.imwrite(Path(__file__).resolve().parents[2] / "site/img/ch10/grasp_torsion.png",
                np.concatenate(images, axis=1))