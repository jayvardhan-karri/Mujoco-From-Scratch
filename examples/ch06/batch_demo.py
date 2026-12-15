"""mujoco.batch: many copies of one model, stepped together on all CPU cores (closed loop)."""
import time
from pathlib import Path

import mujoco
import mujoco.batch                                # a submodule: import it explicitly
import numpy as np

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parents[1] / "ch05" / "two_link_arm.xml"))
NSIM, DECIMATION, NCONTROL = 256, 2, 500            # 256 arms, 250 Hz control for 2 s
rng = np.random.default_rng(0)
targets = rng.uniform(-1.0, 1.0, (NSIM, model.nq))  # every arm gets its own target pose
KP, KD = np.array([60.0, 30.0]), np.array([6.0, 2.0])   # gains from the 5.x exercise

# --- the batch -------------------------------------------------------------
batch = mujoco.batch.Batch(model, NSIM)             # nthread=0: use all CPUs
qpos, qvel = batch.bind("qpos"), batch.bind("qvel") # live (NSIM, nq) views
ctrl, bias = batch.bind("ctrl"), batch.bind("qfrc_bias")
start = time.perf_counter()
for _ in range(NCONTROL):
    ctrl[:] = KP * (targets - qpos) - KD * qvel + bias   # one NumPy line controls all 256 arms
    batch.step(nstep=DECIMATION)
t_batch = time.perf_counter() - start
err_batch = np.abs(targets - qpos).max()

# --- the same thing with a list of MjData and a Python loop ----------------
datas = [mujoco.MjData(model) for _ in range(NSIM)]
start = time.perf_counter()
for _ in range(NCONTROL):
    for i, d in enumerate(datas):
        d.ctrl[:] = KP * (targets[i] - d.qpos) - KD * d.qvel + d.qfrc_bias
        for _ in range(DECIMATION):
            mujoco.mj_step(model, d)
t_loop = time.perf_counter() - start
err_loop = max(np.abs(targets[i] - d.qpos).max() for i, d in enumerate(datas))

print(f"batch ({batch.nthread} threads): {t_batch:.3f} s, worst final error {err_batch:.4f} rad")
print(f"python loop        : {t_loop:.3f} s, worst final error {err_loop:.4f} rad")
print(f"speed-up: {t_loop / t_batch:.1f}x")
