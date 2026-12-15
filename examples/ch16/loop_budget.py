"""Lesson 16.7: where the time goes in one control step of 4096 drones (the loop of lesson 16.8).

Times each piece separately: physics (CUDA graph, 2 steps), GPU -> CPU copies, CPU -> GPU copies,
the NumPy controller, and getting ONE world back as a full MjData. Plus raw copy bandwidth.
Run:  .venv\\Scripts\\python.exe tools\\run_heavy.py examples\\ch16\\loop_budget.py
"""
import sys

import mujoco
import numpy as np
import warp as wp

import gpu_utils as gu
from swarm_controller import BatchFlightController

sys.path.insert(0, str(gu.ROOT / "examples" / "ch11"))
import quadlib as ql  # noqa: E402

mjw = gu.mjw
N = 4096
mjm = mujoco.MjModel.from_xml_path(str(gu.QUAD_XML))
m, d = gu.make_batch(mjm, N, nconmax=8, njmax=32, keyframe=0)
physics = gu.capture(m, d, nsub=2)
ctl = BatchFlightController(N, ql.total_mass(mjm), ql.body_inertia(mjm), ql.allocation_matrix(mjm),
                            *mjm.actuator_ctrlrange[0])
qpos, qvel = d.qpos.numpy(), d.qvel.numpy()
target = qpos[:, :3] + 1.0
thrust = ctl.update(qpos, qvel, target)
mjd = mujoco.MjData(mjm)

parts = {
    "physics: 2 steps, one graph launch": lambda: wp.capture_launch(physics),
    "download qpos (4096 x 7 floats)": lambda: d.qpos.numpy(),
    "download qvel (4096 x 6 floats)": lambda: d.qvel.numpy(),
    "upload ctrl (4096 x 4 floats)": lambda: d.ctrl.assign(thrust),
    "NumPy controller for 4096 drones": lambda: ctl.update(qpos, qvel, target),
    "one world -> MjData (get_data_into)": lambda: mjw.get_data_into(mjd, mjm, d, world_id=5),
    "one world -> MjData (qpos + mj_forward)": lambda: gu.world_to_mjdata(mjm, d, 5, mjd),
}
for name, fn in parts.items():
    fn()                                                   # warm-up (first call may compile)
    print(f"{name:42s} {gu.timed(fn, repeat=200) * 1e3:7.3f} ms")

big = wp.zeros(16 * 2**20, dtype=float)                    # 64 MB on the GPU
host = big.numpy()
down = gu.timed(lambda: big.numpy(), repeat=10)
up = gu.timed(lambda: big.assign(host), repeat=10)
print(f"bandwidth for a 64 MB array: GPU -> CPU {64 / 1024 / down:.1f} GB/s, CPU -> GPU {64 / 1024 / up:.1f} GB/s")
