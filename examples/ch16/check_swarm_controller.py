"""Lesson 16.8: test the vectorized controller against chapter 11's one-drone controller.

200 random drone states; for each, quadlib.FlightController (one drone at a time) and
BatchFlightController (all 200 at once) must give the same motor thrusts, call after call.
CPU only, runs in about a second.
"""
import sys

import mujoco
import numpy as np

import gpu_utils as gu
from swarm_controller import BatchFlightController

sys.path.insert(0, str(gu.ROOT / "examples" / "ch11"))
import quadlib as ql  # noqa: E402

N = 200
rng = np.random.default_rng(3)
mjm = mujoco.MjModel.from_xml_path(str(gu.QUAD_XML))
f_min, f_max = mjm.actuator_ctrlrange[0]
batch = BatchFlightController(N, ql.total_mass(mjm), ql.body_inertia(mjm), ql.allocation_matrix(mjm),
                              f_min, f_max, dt=0.004)
singles = [ql.FlightController(mjm, dt=0.004) for _ in range(N)]

qpos = np.zeros((N, 7))
qpos[:, :3] = rng.uniform(-2, 2, (N, 3))
qpos[:, 3:7] = rng.normal(size=(N, 4))
qpos[:, 3:7] /= np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)     # random attitudes
qpos[:, 3:7] *= np.sign(qpos[:, 3:4])                                     # w >= 0
qvel = rng.normal(0, 1.0, (N, 6))
target = rng.uniform(-2, 2, (N, 3))

for call in range(3):                                  # 3 calls: the integrators must agree too
    f_batch = batch.update(qpos, qvel, target)
    f_single = np.array([c.update({"pos": qpos[i, :3], "quat": qpos[i, 3:7], "vel": qvel[i, :3],
                                   "omega": qvel[i, 3:6]}, target[i]) for i, c in enumerate(singles)])
    print(f"call {call + 1}: largest thrust difference {np.abs(f_batch - f_single).max():.2e} N, "
          f"{(f_single == f_min).mean() * 100:.0f} % of motors at 0 N, "
          f"{(f_single == f_max).mean() * 100:.0f} % at {f_max:.0f} N")
