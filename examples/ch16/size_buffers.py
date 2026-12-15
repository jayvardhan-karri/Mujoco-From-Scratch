"""Lesson 16.4: how big must MuJoCo Warp's contact and constraint buffers be? Measure it on the CPU.

Runs many short, deliberately rough episodes (random orientation, spin and controls) and records the
largest number of contacts (ncon) and constraint rows (nefc) any step needed.
"""
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(0)


def worst_case(path, ctrl_low, ctrl_high, nepisode=200, nstep=1000):
    m = mujoco.MjModel.from_xml_path(str(path))
    d = mujoco.MjData(m)
    max_ncon = max_nefc = 0
    for _ in range(nepisode):
        mujoco.mj_resetDataKeyframe(m, d, 0)
        quat = rng.normal(size=4)
        d.qpos[3:7] = quat / np.linalg.norm(quat)            # random orientation (free joint quaternion)
        d.qpos[2] = rng.uniform(0.2, 1.0)                    # random height
        d.qvel[:6] = rng.normal(scale=[1, 1, 1, 5, 5, 5])    # random linear and angular velocity
        for _ in range(nstep):
            d.ctrl[:] = rng.uniform(ctrl_low, ctrl_high, m.nu)  # random controls every step
            mujoco.mj_step(m, d)
            max_ncon, max_nefc = max(max_ncon, d.ncon), max(max_nefc, d.nefc)
    return max_ncon, max_nefc


# drone: thrust below hover (2.24 N), so it always comes down and tumbles; rover: full torque range
for name, low, high in (("quadrotor_gpu.xml", 0.0, 2.0), ("rover_gpu.xml", -1.5, 1.5)):
    ncon, nefc = worst_case(HERE / name, low, high)
    print(f"{name:18s} worst case over 200 rough episodes: ncon = {ncon:2d}, nefc = {nefc:3d}")
