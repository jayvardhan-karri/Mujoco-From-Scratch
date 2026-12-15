"""Lesson 16.5: per-world resets, the way an RL environment needs them.

4096 drones get random motor commands (a "random policy"). A world is done when its
drone leaves a 1 m box around the start or after 2 s. Done worlds - and only those -
are reset to a random start, while all the others keep flying.
Run:  .venv\\Scripts\\python.exe tools\\run_heavy.py examples\\ch16\\batch_resets.py
"""
import time

import mujoco
import numpy as np
import warp as wp

import gpu_utils as gu
mjw = gu.mjw

NWORLD, HOVER, T_MAX = 4096, 2.241585, 2.0
rng = np.random.default_rng(1)
mjm = mujoco.MjModel.from_xml_path(str(gu.QUAD_XML))
m, d = gu.make_batch(mjm, NWORLD, keyframe=0)
reset = gu.Resetter(m, d, key=0)                   # keyframe 0 = hover, motors spun up
physics = gu.capture(m, d, nsub=2)                 # one control period = 2 physics steps


def random_starts():
    qpos = np.tile(mjm.key_qpos[0], (NWORLD, 1))
    qpos[:, :3] += rng.uniform(-0.2, 0.2, (NWORLD, 3))   # near (0, 0, 1)
    return qpos


reset(np.ones(NWORLD, bool), random_starts())
episodes, lengths = 0, []
t0 = time.perf_counter()
for k in range(1500):                                      # 1500 control steps = 6 s
    d.ctrl.assign(HOVER + rng.normal(0.0, 0.25, (NWORLD, 4)))   # random command per motor
    wp.capture_launch(physics)
    pos, t = d.qpos.numpy()[:, :3], d.time.numpy()         # small copies, every control step
    done = (np.abs(pos - [0, 0, 1]).max(axis=1) > 1.0) | (t >= T_MAX)
    if done.any():
        episodes += done.sum()
        lengths += list(t[done])
        reset(done, random_starts())                       # only the done worlds change
    if (k + 1) % 500 == 0:
        print(f"t = {(k + 1) * 0.004:.0f} s: {episodes:5d} episodes finished so far, "
              f"{done.sum():3d} worlds reset in this step")
print(f"wall time {time.perf_counter() - t0:.1f} s for {1500 * 2 * NWORLD / 1e6:.1f} M steps")
lengths = np.array(lengths)
print(f"mean episode length {lengths.mean():.2f} s, "
      f"{(lengths < T_MAX - 1e-3).mean() * 100:.0f} % ended by leaving the box")
print("time of 5 worlds right now:", np.round(d.time.numpy()[:5], 3))
