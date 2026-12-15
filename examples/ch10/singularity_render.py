"""Render the bent and the fully stretched (singular) Panda poses side by side."""
from pathlib import Path

import imageio
import mujoco
import numpy as np

from panda_utils import load_panda

model, data = load_panda()
cam = mujoco.MjvCamera()
cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [0.35, 0, 0.45], 1.9, 90, -10

images = []
with mujoco.Renderer(model, height=320, width=320) as renderer:
    for q in ([0, 0.3, 0, -2.2, 0, 2.5, 0], [0, 1.0, 0, -0.467, 0, 2.957, 0]):
        data.qpos[:7] = q
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        images.append(renderer.render())
out = Path(__file__).resolve().parents[2] / "site/img/ch10/singularity_poses.png"
imageio.imwrite(out, np.concatenate(images, axis=1))
print("saved", out.name)
