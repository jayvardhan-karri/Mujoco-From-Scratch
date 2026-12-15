"""Lesson 16.x, exercise 1: the same drone on the Moon, on Mars and on Earth - one batch, per-world gravity.

1536 worlds: 512 per planet. Motors off, dropped from 10 m, 0.5 s of free fall. Gravity is an
option, so the whole m.opt.gravity array is replaced by one with a wp.vec3 per world.
Run:  .venv\\Scripts\\python.exe tools\\run_heavy.py examples\\ch16\\ex_gravity_worlds.py
"""
import mujoco
import numpy as np
import warp as wp

import gpu_utils as gu
mjw = gu.mjw

G = {"Moon": 1.62, "Mars": 3.71, "Earth": 9.81}
NWORLD = 512 * len(G)
mjm = mujoco.MjModel.from_xml_path(str(gu.QUAD_XML))
m, d = gu.make_batch(mjm, NWORLD, keyframe=0)

g = np.repeat(list(G.values()), 512)                       # world i -> its planet's gravity
m.opt.gravity = wp.array(np.stack([0 * g, 0 * g, -g], axis=1), dtype=wp.vec3)
qpos = d.qpos.numpy()
qpos[:, 2] = 10.0
d.qpos.assign(qpos)
d.ctrl.zero_()                                             # motors off ...
d.act.zero_()                                              # ... and already spun down
graph = gu.capture(m, d, nsub=250)                         # 0.5 s, captured AFTER setting gravity
wp.capture_launch(graph)

z = d.qpos.numpy()[:, 2]
t, dt = 0.5, mjm.opt.timestep
for k, (planet, gk) in enumerate(G.items()):
    fall = 10.0 - z[512 * k:512 * (k + 1)]
    print(f"{planet:5s}: fell {fall.mean():.4f} m (spread {np.ptp(fall):.1e} m), "
          f"predicted 0.5 g t (t + dt) = {0.5 * gk * t * (t + dt):.4f} m")
