"""Lesson 16.5: look at a few of 4096 GPU worlds - copy their qpos into a CPU MjData and render.

The drones get random motor commands for 0.6 s (like batch_resets.py). Then one qpos
download, nine mj_forward calls and nine renders give a 3 x 3 picture of nine worlds.
Run:  .venv\\Scripts\\python.exe tools\\run_heavy.py examples\\ch16\\batch_render_grid.py
"""
import mediapy
import mujoco
import numpy as np
import warp as wp

import gpu_utils as gu

NWORLD, HOVER = 4096, 2.241585
rng = np.random.default_rng(5)
mjm = mujoco.MjModel.from_xml_path(str(gu.QUAD_XML))
m, d = gu.make_batch(mjm, NWORLD, keyframe=0)
physics = gu.capture(m, d, nsub=2)
for _ in range(150):                                      # 0.6 s of random commands
    d.ctrl.assign(HOVER + rng.normal(0.0, 0.4, (NWORLD, 4)))
    wp.capture_launch(physics)

qpos = d.qpos.numpy()                                     # ONE download for all worlds
worlds = [0, 1, 2, 3, 4, 5, 6, 7, int(np.argmin(qpos[:, 2]))]   # eight worlds + the lowest drone
mjd = mujoco.MjData(mjm)                                  # a CPU "viewing" data
with mujoco.Renderer(mjm, height=200, width=260) as renderer:
    frames = gu.render_worlds(mjm, qpos, worlds, renderer, mjd, camera="chase")
mediapy.write_image(gu.IMG / "render_grid.png", gu.tile(frames, ncol=3))
for w in worlds:
    print(f"world {w:4d}: z = {qpos[w, 2]:.2f} m, tilt = "
          f"{np.degrees(2 * np.arccos(np.clip(np.hypot(qpos[w, 3], qpos[w, 6]), 0, 1))):5.1f} deg")
