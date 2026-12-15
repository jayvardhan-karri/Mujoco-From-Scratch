"""Lesson 16.5: the skeleton of every batched MuJoCo Warp script.

1024 copies of the GPU-friendly quadrotor (lesson 16.4), each starting at its own height and
flying with its own (constant) motor thrust. Run:
    .venv\\Scripts\\python.exe tools\\run_heavy.py examples\\ch16\\batch_hello.py
"""
from pathlib import Path

import mujoco
import numpy as np
import warp as wp

wp.config.log_level = wp.LOG_WARNING        # quiet: no line per compiled GPU module
import mujoco_warp as mjw  # noqa: E402

XML = Path(__file__).resolve().parent / "quadrotor_gpu.xml"     # the ch11 drone, GPU-friendly (16.4)
NWORLD = 1024

# 1. load on the CPU as usual, 2. copy the model to the GPU, 3. allocate nworld states
mjm = mujoco.MjModel.from_xml_path(str(XML))
m = mjw.put_model(mjm)
d = mjw.make_data(mjm, nworld=NWORLD)
print("qpos:", d.qpos.shape, d.qpos.dtype, "on", d.qpos.device, "| ctrl:", d.ctrl.shape)

# 4. per-world initial state and controls: build NumPy arrays, copy them in with .assign()
mjw.reset_data_keyframe(m, d, 0)                     # every world: hover keyframe (z = 1 m)
qpos = d.qpos.numpy()                                # GPU -> CPU copy, shape (1024, 7)
qpos[:, 2] = np.linspace(1.0, 2.5, NWORLD)           # world i starts at its own height
d.qpos.assign(qpos)                                  # CPU -> GPU copy
thrust = np.linspace(2.0, 2.5, NWORLD)               # newtons per motor, one value per world
d.ctrl.assign(np.repeat(thrust[:, None], 4, axis=1))
d.act.assign(np.repeat(thrust[:, None], 4, axis=1))  # motors already spun up (filter state)

# 5. step all worlds; read back only what we need, only now and then
for step in range(1, 501):                           # 500 x 2 ms = 1 s
    mjw.step(m, d)                                   # one step of ALL worlds, in place
    if step % 125 == 0:
        z = d.qpos.numpy()[:, 2]                     # copy, then keep one column
        print(f"t = {step * mjm.opt.timestep:.2f} s   z[0] = {z[0]:.3f}   "
              f"z[511] = {z[511]:.3f}   z[1023] = {z[1023]:.3f}")

# check one world against physics: a = 4 * thrust / mass - g, z = z0 + a t^2 / 2
mass = mjm.body_subtreemass[1]
a = 4 * thrust[1023] / mass - 9.81
print(f"world 1023 by hand: {2.5 + 0.5 * a * 1.0**2:.3f} m")
