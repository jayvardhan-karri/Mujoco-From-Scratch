# check_site: skip   (GPU benchmark; compiles convex-collision kernels on the first run; use tools/run_heavy.py)
"""Lesson 16.4: how much faster are the GPU-friendly models? Before/after on CPU, MJX and MuJoCo Warp.

CPU  = plain mj_step, 1 thread.   MJX = jax.vmap over 1024 worlds, JAX on the CPU (Windows has no GPU JAX).
Warp = MuJoCo Warp on the GPU, 2048 worlds, CUDA graph.

Scenarios (each world starts in the same state):
  quadrotor, landed : sitting on the floor with the motors off (4+ contacts all the time)
  quadrotor, hover  : keyframe "hover" in the air (no contacts)
  rover, driving    : keyframe "drive", full torque on all wheels, over the rocks
"""
import time
from pathlib import Path

import jax
import mujoco
import numpy as np
import warp as wp

wp.config.log_level = wp.LOG_WARNING     # no line per compiled GPU module
import mujoco_warp as mjw  # noqa: E402
from mujoco import mjx  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
NWORLD, NSTEPS = 2048, 500
CASES = [  # label, before, after, keyframe (None = model defaults), tuned (nconmax, njmax) for the after model
    ("quadrotor, landed", "examples/ch11/quadrotor.xml", "examples/ch16/quadrotor_gpu.xml", None, (8, 32)),
    ("quadrotor, hover", "examples/ch11/quadrotor.xml", "examples/ch16/quadrotor_gpu.xml", 0, (8, 32)),
    ("rover, driving", "examples/ch16/rover.xml", "examples/ch16/rover_gpu.xml", 0, (16, 48)),
]


def cpu_speed(m, key, nsteps=5000):
    d = mujoco.MjData(m)
    if key is not None:
        mujoco.mj_resetDataKeyframe(m, d, key)
    t0 = time.perf_counter()
    for _ in range(nsteps):
        mujoco.mj_step(m, d)
    return nsteps / (time.perf_counter() - t0)


def mjx_speed(m, key, nworld=1024, nsteps=50):
    try:
        mx = mjx.put_model(m)
    except NotImplementedError:
        return float("nan")                             # this model can't run in MJX-JAX at all
    d = mujoco.MjData(m)
    if key is not None:
        mujoco.mj_resetDataKeyframe(m, d, key)
    dx = mjx.put_data(m, d)
    batch = jax.vmap(lambda _: dx)(np.arange(nworld))   # nworld copies of the same state
    run = jax.jit(jax.vmap(lambda d: jax.lax.fori_loop(0, nsteps, lambda i, d: mjx.step(mx, d), d)))
    run(batch).qpos.block_until_ready()                 # compile
    t0 = time.perf_counter()
    run(batch).qpos.block_until_ready()
    return nworld * nsteps / (time.perf_counter() - t0)


def warp_speed(m, key, nconmax=None, njmax=None):
    mw = mjw.put_model(m)
    mw.opt.warn_overflow = 0
    dw = mjw.make_data(m, nworld=NWORLD, nconmax=nconmax, njmax=njmax)
    if key is not None:
        mjw.reset_data_keyframe(mw, dw, key)
    mjw.step(mw, dw)                                     # compile + load kernels
    with wp.ScopedCapture() as cap:
        mjw.step(mw, dw)
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(NSTEPS):
        wp.capture_launch(cap.graph)
    wp.synchronize()
    sps = NWORLD * NSTEPS / (time.perf_counter() - t0)
    return sps, int(dw.nacon.numpy()[0]) / NWORLD, dw.qpos.numpy()[:, :3].mean(axis=0)


print(f"{'case':18s} {'model':19s} {'CPU':>9s} {'MJX (CPU)':>10s} {'Warp (GPU)':>11s} {'contacts':>9s}")
for label, before, after, key, (nconmax, njmax) in CASES:
    runs = [(Path(before).name, before, None, None), (Path(after).name, after, None, None),
            (Path(after).name + " *", after, nconmax, njmax)]
    for name, path, nc, nj in runs:
        m = mujoco.MjModel.from_xml_path(str(ROOT / path))
        cpu = cpu_speed(m, key)
        mjx_sps = mjx_speed(m, key) if nc is None else float("nan")
        gpu, ncon, _ = warp_speed(m, key, nc, nj)
        mjx_txt = "-" if nc is not None else ("fails" if np.isnan(mjx_sps) else f"{mjx_sps:,.0f}")
        print(f"{label:18s} {name:19s} {cpu:9,.0f} {mjx_txt:>10s} {gpu:11,.0f} {ncon:9.1f}")
print("steps/s; contacts = average per world at the end of the Warp run")
print("* = with tuned buffer sizes make_data(nconmax, njmax); the other Warp rows use the defaults")
