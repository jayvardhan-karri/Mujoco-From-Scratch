"""mujoco.rollout: simulate many trajectories from many initial states, in C, on many threads."""
import os
import time
from pathlib import Path

import mujoco
import numpy as np
from mujoco import rollout

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parents[1] / "ch05" / "two_link_arm.xml"))
NBATCH, NSTEP = 256, 1000                       # 256 arms, 2 s each

# Build 256 initial states with random joint angles (full physics state: time, qpos, qvel, act...)
spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
nstate = mujoco.mj_stateSize(model, spec)
rng = np.random.default_rng(0)
data = mujoco.MjData(model)
initial = np.zeros((NBATCH, nstate))
for i in range(NBATCH):
    mujoco.mj_resetData(model, data)
    data.qpos[:] = rng.uniform(-1.0, 1.0, model.nq)
    mujoco.mj_getState(model, data, initial[i], spec)

# 1) a plain Python loop
start = time.perf_counter()
final_loop = np.zeros((NBATCH, model.nq))
for i in range(NBATCH):
    mujoco.mj_setState(model, data, initial[i], spec)
    for _ in range(NSTEP):
        mujoco.mj_step(model, data)
    final_loop[i] = data.qpos
t_loop = time.perf_counter() - start
print(f"{'Python loop':20s}: {t_loop:6.3f} s  for {NBATCH} x {NSTEP} steps")

# 2) rollout with one MjData (one thread), then 3) with one MjData per thread
for label, datas in [("rollout, 1 thread", mujoco.MjData(model)),
                     (f"rollout, {os.cpu_count()} threads", [mujoco.MjData(model) for _ in range(os.cpu_count())])]:
    start = time.perf_counter()
    state, sensordata = rollout.rollout(model, datas, initial, nstep=NSTEP)
    t = time.perf_counter() - start
    final_qpos = state[:, -1, 1:1 + model.nq]   # state layout: [time, qpos, qvel, ...]
    same = np.allclose(final_qpos, final_loop)
    print(f"{label:20s}: {t:6.3f} s  (speed-up vs loop: {t_loop / t:4.1f}x), same result: {same}")
print("state array shape:", state.shape)
