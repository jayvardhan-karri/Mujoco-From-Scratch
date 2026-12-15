# check_site: skip   (GPU benchmark, ~2-4 minutes; run it with tools/run_heavy.py)
"""Lesson 16.1: throughput (simulation steps per second) versus the number of worlds.

Two models: the GPU-friendly quadrotor of lesson 16.4 hovering in the air (no contacts) and the
full Unitree Go2 collapsing onto the floor with zero torque (many contacts, many convex pairs).
For each nworld we time three ways of stepping nworld independent copies:
  CPU 1 thread : plain mj_step in a Python loop, one world after the other
  CPU batch    : mujoco.batch.Batch on all CPU threads, one batch.step() call per step
  GPU Warp     : MuJoCo Warp, one CUDA-graph launch steps all worlds at once
Saves site/img/ch16/nworld_sweep.png.
"""
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import warp as wp  # noqa: E402

wp.config.log_level = wp.LOG_WARNING
import mujoco_warp as mjw  # noqa: E402
from mujoco.batch import Batch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MODELS = {"quadrotor_gpu (no contacts)": (ROOT / "examples/ch16/quadrotor_gpu.xml", 8, 32, 4096),
          "Go2 full model (contacts)": (ROOT / "third_party/mujoco_menagerie/unitree_go2/scene.xml", 32, 192, 2048)}
NWORLDS = [1, 4, 16, 64, 256, 1024, 2048, 4096]
NTHREAD = os.cpu_count()


def cpu_one_thread(m, nsteps=2000):
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    t0 = time.perf_counter()
    for _ in range(nsteps):
        mujoco.mj_step(m, d)
    return nsteps / (time.perf_counter() - t0)       # does not depend on nworld: worlds run one by one


def cpu_batch(m, nworld, nsteps):
    batch = Batch(m, nsim=nworld, nthread=NTHREAD)    # nworld simulations on a CPU thread pool
    batch.reset(keyframe=0)
    batch.step()                                       # warm-up
    t0 = time.perf_counter()
    for _ in range(nsteps):
        batch.step()                                   # every simulation advances one step
    return nworld * nsteps / (time.perf_counter() - t0)


def gpu_warp(m, nworld, nconmax, njmax, nsteps=200):
    mw = mjw.put_model(m)
    dw = mjw.make_data(m, nworld=nworld, nconmax=nconmax, njmax=njmax)
    mjw.reset_data_keyframe(mw, dw, 0)
    mjw.step(mw, dw)                                   # compiles / loads the kernels
    with wp.ScopedCapture() as capture:                # record one step as a CUDA graph
        mjw.step(mw, dw)
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(nsteps):
        wp.capture_launch(capture.graph)
    wp.synchronize()                                   # wait until the GPU has really finished
    return nworld * nsteps / (time.perf_counter() - t0)


fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), dpi=110, sharey=True)
print(f"GPU: {wp.get_device('cuda:0').name}, CPU threads: {NTHREAD}")
for ax, (name, (path, nconmax, njmax, maxworld)) in zip(axes, MODELS.items()):
    m = mujoco.MjModel.from_xml_path(str(path))
    one = cpu_one_thread(m)
    print(f"\n{name}   CPU 1 thread: {one:,.0f} steps/s")
    print(f"{'nworld':>7s} {'CPU batch':>14s} {'GPU Warp':>14s}   GPU/CPU")
    rows = []
    for nworld in [n for n in NWORLDS if n <= maxworld]:
        cpu = cpu_batch(m, nworld, nsteps=max(20, 20000 // nworld))
        gpu = gpu_warp(m, nworld, nconmax, njmax)
        rows.append((nworld, cpu, gpu))
        print(f"{nworld:7d} {cpu:14,.0f} {gpu:14,.0f}   {gpu / cpu:6.2f}x")
    n, cpu, gpu = np.array(rows).T
    ax.loglog(n, np.full_like(n, one), "k--", label="CPU, 1 thread")
    ax.loglog(n, cpu, "o-", label=f"CPU Batch, {NTHREAD} threads")
    ax.loglog(n, gpu, "s-", label="GPU, MuJoCo Warp")
    ax.set_title(name, fontsize=9)
    ax.set_xlabel("number of worlds (nworld)")
    ax.grid(True, which="both", alpha=0.3)
axes[0].set_ylabel("simulation steps per second")
axes[0].legend(fontsize=8)
fig.tight_layout()
out = ROOT / "site/img/ch16/nworld_sweep.png"
fig.savefig(out)
print("\nsaved", out.relative_to(ROOT))
print(f"peak GPU memory used by Warp arrays: {wp.get_mempool_used_mem_high('cuda:0') / 2**20:.0f} MiB")
