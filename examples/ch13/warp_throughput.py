# check_site: skip   (GPU benchmark; the first run compiles GPU kernels for minutes)
"""Lesson 13.5: steps per second -- CPU MuJoCo (1 thread and all threads) vs MuJoCo Warp on the GPU.

Models: the Skydio X2 drone (no contacts), and the Unitree Go2 quadruped (falling onto the floor
from 'home' with zero torque, so it has plenty of contacts) in its normal and its GPU-friendly
"_mjx" variant (sphere-only collisions).
The first run compiles many GPU kernels (several minutes); later runs use Warp's kernel cache.
Results depend heavily on the machine; the numbers in the lesson are from a laptop RTX 3050 Ti.
"""
import gc
import os
import time
from pathlib import Path

import mujoco
import numpy as np
import warp as wp

wp.config.log_level = wp.LOG_WARNING   # before importing mujoco_warp: no line per GPU kernel loaded
import mujoco_warp as mjw  # noqa: E402
from mujoco import rollout  # noqa: E402

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"
MODELS = {"X2 drone": MENAGERIE / "skydio_x2" / "x2.xml",
          "Go2 quadruped": MENAGERIE / "unitree_go2" / "scene.xml",
          "Go2 quadruped, MJX variant": MENAGERIE / "unitree_go2" / "scene_mjx.xml"}
NSTEP = 200


def cpu_single(m):
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    t0 = time.perf_counter()
    for _ in range(NSTEP * 10):
        mujoco.mj_step(m, d)
    return NSTEP * 10 / (time.perf_counter() - t0)


def cpu_threads(m, nbatch=512):
    nthread = os.cpu_count()
    datas = [mujoco.MjData(m) for _ in range(nthread)]
    mujoco.mj_resetDataKeyframe(m, datas[0], 0)
    spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
    state0 = np.zeros(mujoco.mj_stateSize(m, spec))
    mujoco.mj_getState(m, datas[0], state0, spec)
    initial = np.tile(state0, (nbatch, 1))
    ctrl = np.tile(datas[0].ctrl, (nbatch, NSTEP, 1))
    with rollout.Rollout(nthread=nthread) as r:
        r.rollout(m, datas, initial, ctrl)                 # warm-up
        t0 = time.perf_counter()
        r.rollout(m, datas, initial, ctrl)
    return nbatch * NSTEP / (time.perf_counter() - t0), nthread


def gpu_warp(m, nworld):
    mw = mjw.put_model(m)
    mw.opt.warn_overflow = 0                               # MJX variant: silence "iterations limit" spam
    dw = mjw.make_data(m, nworld=nworld, nconmax=32, njmax=192)   # per-world buffer sizes
    mjw.reset_data_keyframe(mw, dw, 0)
    mjw.step(mw, dw)                                       # compile kernels (first call is slow)
    with wp.ScopedCapture() as capture:                    # record one step as a CUDA graph
        mjw.step(mw, dw)
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(NSTEP):
        wp.capture_launch(capture.graph)
    wp.synchronize()
    return nworld * NSTEP / (time.perf_counter() - t0), dw


print("GPU:", wp.get_device("cuda:0").name)
for name, path in MODELS.items():
    m = mujoco.MjModel.from_xml_path(str(path))
    print(f"\n{name}: nv={m.nv}, timestep={m.opt.timestep}")
    print(f"  CPU, 1 thread         : {cpu_single(m):12,.0f} steps/s")
    sps, nthread = cpu_threads(m)
    print(f"  CPU, {nthread} threads (rollout): {sps:12,.0f} steps/s")
    for nworld in (512, 1024, 2048):                       # kept small: 4 GB GPU, shared 16 GB RAM
        try:
            sps, dw = gpu_warp(m, nworld)
        except RuntimeError as err:                        # e.g. out of GPU memory
            print(f"  GPU Warp, nworld={nworld:5d}: failed ({str(err)[:60]})")
            break
        z = dw.qpos.numpy()[:, 2]
        print(f"  GPU Warp, nworld={nworld:5d}: {sps:12,.0f} steps/s   (base z of world 0: {z[0]:.3f})")
        del dw
        gc.collect()
