# check_site: skip   (compiles GPU kernels and JAX programs: minutes on the first run)
"""Lesson 16.3: will this model run on MJX and on MuJoCo Warp? Try it and report the real errors.

    python examples/ch16/check_gpu_support.py path/to/model.xml [more.xml ...] [--nsteps 100] [--no-mjx]

For each model:
  1. lists the collision pairs by geom type, with the collider MuJoCo Warp would use
     (primitive = fast analytic, convex = general GJK/EPA, slower) and whether MJX-JAX has one at all;
  2. MJX (JAX implementation): put_model, put_data, jit-compile and run nsteps;
  3. MuJoCo Warp: put_model, put_data (2 worlds), run nsteps on the GPU;
  4. compares the final qpos of both with plain MuJoCo on the CPU (float64).
Run it through tools/run_heavy.py: it uses the GPU.
"""
import argparse
import time

import jax
import mujoco
import numpy as np
import warp as wp

wp.config.log_level = wp.LOG_WARNING        # quiet: no line per GPU module loaded
import mujoco_warp as mjw                    # noqa: E402
from mujoco import mjx                       # noqa: E402

import gpulib                                # noqa: E402  (examples/ch16/gpulib.py)


def short(err, n=160):
    text = f"{type(err).__name__}: {err}".replace("\n", " ")
    return text if len(text) <= n else text[:n] + "..."


def cpu_reference(m, nsteps):
    d = mujoco.MjData(m)
    if m.nkey:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    d0 = mujoco.MjData(m)
    mujoco.mj_copyData(d0, m, d)
    for _ in range(nsteps):
        mujoco.mj_step(m, d)
    return d0, d.qpos.copy()


def try_mjx(m, d0, nsteps):
    try:
        mx = mjx.put_model(m)
        dx = mjx.put_data(m, d0)
    except Exception as err:                 # noqa: BLE001  (we want to see *any* failure)
        return f"put_model FAILED  {short(err)}", None
    run = jax.jit(lambda d: jax.lax.fori_loop(0, nsteps, lambda i, d: mjx.step(mx, d), d))
    try:
        t0 = time.perf_counter()
        qpos = np.asarray(run(dx).qpos)
        return f"OK  ({nsteps} steps incl. compile: {time.perf_counter() - t0:.1f} s)", qpos
    except Exception as err:                 # noqa: BLE001
        return f"step FAILED  {short(err)}", None


def try_warp(m, d0, nsteps):
    try:
        mw = mjw.put_model(m)
        dw = mjw.put_data(m, d0, nworld=2)
    except Exception as err:                 # noqa: BLE001
        return f"put_model FAILED  {short(err)}", None
    try:
        t0 = time.perf_counter()
        mjw.step(mw, dw)                     # the first call compiles the GPU kernels
        wp.synchronize()
        t_first = time.perf_counter() - t0
        mw.opt.warn_overflow = 0             # warnings (if any) were printed once; don't repeat them
        for _ in range(nsteps - 1):
            mjw.step(mw, dw)
        qpos = dw.qpos.numpy()[0]
        return f"OK  (first step incl. compile: {t_first:.1f} s)", qpos
    except Exception as err:                 # noqa: BLE001
        return f"step FAILED  {short(err)}", None


def check(path, nsteps, no_mjx=False):
    m = mujoco.MjModel.from_xml_path(path)
    print(f"\n=== {path}")
    print(f"nq={m.nq} nv={m.nv} ngeom={m.ngeom} collision geoms={len(gpulib.collision_geoms(m))} "
          f"integrator={mujoco.mjtIntegrator(m.opt.integrator).name} cone={mujoco.mjtCone(m.opt.cone).name}")
    print("candidate pairs       count  Warp collider  MJX-JAX")
    for (a, b), n in sorted(gpulib.pair_type_counts(m).items(), key=lambda kv: -kv[1]):
        mjx_ok = "yes" if gpulib.mjx_has_collider(a, b) else "NO"
        print(f"  {a + '-' + b:20s}{n:6d}  {gpulib.warp_collider(a, b):13s}  {mjx_ok}")
    d0, q_cpu = cpu_reference(m, nsteps)
    for name, fn, skip in (("MJX (JAX)", try_mjx, no_mjx), ("MuJoCo Warp", try_warp, False)):
        if skip:
            print(f"{name:12s}: skipped (--no-mjx)")
            continue
        status, q = fn(m, d0, nsteps)
        diff = "" if q is None else f"   max|qpos - CPU| after {nsteps} steps = {np.abs(q - q_cpu).max():.2e}"
        print(f"{name:12s}: {status}{diff}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--nsteps", type=int, default=100)
    parser.add_argument("--no-mjx", action="store_true",
                        help="skip the MJX step (JAX can need many minutes to compile big mesh-mesh models)")
    args = parser.parse_args()
    print("JAX devices:", jax.devices(), "| Warp device:", wp.get_device("cuda:0").name)
    for path in args.models:
        check(path, args.nsteps, args.no_mjx)
