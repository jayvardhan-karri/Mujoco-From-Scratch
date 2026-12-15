"""Use IK to drive the simulated Panda's gripper to three targets (pointing down)."""
from pathlib import Path

import imageio
import mujoco
import numpy as np

from ik import solve_ik
from panda_utils import panda_spec

TARGETS = [np.array([0.5, -0.3, 0.2]), np.array([0.3, 0.3, 0.5]), np.array([0.6, 0.1, 0.1])]
DOWN = np.array([0.0, 1.0, 0.0, 0.0])

spec = panda_spec()
for i, p in enumerate(TARGETS):                       # green marker spheres (visual only)
    spec.worldbody.add_site(name=f"target{i}", pos=p, size=[0.015, 0, 0], rgba=[0, 1, 0, 0.6])
model = spec.compile()
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)

cam = mujoco.MjvCamera()
cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [0.4, 0, 0.3], 1.7, 135, -25
images = []
with mujoco.Renderer(model, height=300, width=300) as renderer:
    for p in TARGETS:
        q_goal, ik_err = solve_ik(model, data, "ee", p, DOWN, q_posture=model.key("home").qpos[:7])
        q_start, t0 = data.qpos[:7].copy(), data.time
        while data.time - t0 < 2.5:                   # 2 s min-jerk move + 0.5 s settle
            s = min((data.time - t0) / 2.0, 1.0)
            data.ctrl[:7] = q_start + (q_goal - q_start) * (10 * s**3 - 15 * s**4 + 6 * s**5)
            mujoco.mj_step(model, data)
        sim_err = np.linalg.norm(p - data.site("ee").xpos)
        print(f"target {p}: IK error {ik_err * 1000:.3f} mm, simulated error {sim_err * 1000:.1f} mm")
        renderer.update_scene(data, camera=cam)
        images.append(renderer.render())
out = Path(__file__).resolve().parents[2] / "site/img/ch10/ik_targets.png"
imageio.imwrite(out, np.concatenate(images, axis=1))
