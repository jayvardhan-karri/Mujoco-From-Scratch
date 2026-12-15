# check_site: skip   (uses the GPU and JAX; ~1 minute; run it with tools/run_heavy.py)
"""Lesson 16.4: does the GPU-friendly quadrotor still fly (and land) like the chapter-11 one?

The same open-loop thrust schedule is played on four simulators:
  ch11 quadrotor.xml on the CPU, quadrotor_gpu.xml on the CPU, in MJX (JAX) and in MuJoCo Warp.
0-0.3 s hover, 0.3-0.5 s pitch forward, 0.5-0.7 s pitch back, 0.7-1.2 s hover, then motors off: it falls and lands.
Saves site/img/ch16/quad_cpu_vs_gpu.png.
"""
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import warp as wp  # noqa: E402

wp.config.log_level = wp.LOG_WARNING     # no line per compiled GPU module
import mujoco_warp as mjw  # noqa: E402
from mujoco import mjx  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HOVER, T_END = 2.241585, 2.5


def schedule(model):
    """ctrl for every step: (nstep, 4)."""
    n = int(round(T_END / model.opt.timestep))
    t = np.arange(n) * model.opt.timestep
    ctrl = np.full((n, 4), HOVER)
    pitch = np.array([-1.0, -1.0, 1.0, 1.0]) * 0.03          # front motors down, rear up -> nose down
    ctrl[(t >= 0.3) & (t < 0.5)] += pitch
    ctrl[(t >= 0.5) & (t < 0.7)] -= pitch
    ctrl[t >= 1.2] = 0.0
    return ctrl


def run_cpu(path):
    m = mujoco.MjModel.from_xml_path(str(path))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    out = []
    for u in schedule(m):
        d.ctrl[:] = u
        mujoco.mj_step(m, d)
        out.append(d.qpos[:3].copy())
    return np.array(out)


def run_mjx(path):
    m = mujoco.MjModel.from_xml_path(str(path))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mx, dx = mjx.put_model(m), mjx.put_data(m, d)

    def body(dx, u):
        dx = mjx.step(mx, dx.replace(ctrl=u))
        return dx, dx.qpos[:3]
    _, xyz = jax.jit(lambda dx, us: jax.lax.scan(body, dx, us))(dx, jnp.array(schedule(m)))
    return np.asarray(xyz)


def run_warp(path):
    m = mujoco.MjModel.from_xml_path(str(path))
    mw = mjw.put_model(m)
    dw = mjw.make_data(m, nworld=1, nconmax=8, njmax=32)
    mjw.reset_data_keyframe(mw, dw, 0)
    out = []
    for u in schedule(m):
        dw.ctrl.assign(u[None].astype(np.float32))        # copy this step's ctrl to the GPU
        mjw.step(mw, dw)
        out.append(dw.qpos.numpy()[0, :3])                 # and the position back (fine for 1 world)
    return np.array(out)


runs = {"ch11 model, CPU": run_cpu(ROOT / "examples/ch11/quadrotor.xml"),
        "GPU model, CPU": run_cpu(ROOT / "examples/ch16/quadrotor_gpu.xml"),
        "GPU model, MJX": run_mjx(ROOT / "examples/ch16/quadrotor_gpu.xml"),
        "GPU model, Warp": run_warp(ROOT / "examples/ch16/quadrotor_gpu.xml")}
ref = runs["GPU model, CPU"]
t = np.arange(len(ref)) * 0.002
fly = t < 1.2
for name, xyz in runs.items():
    err = np.abs(xyz - ref).max(axis=1)
    print(f"{name:16s} final xyz = {np.round(xyz[-1], 4)}   max |diff| vs GPU model on CPU: "
          f"in flight {err[fly].max():.1e} m, after landing {err[~fly].max():.1e} m")

fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), dpi=110)
for (name, xyz), style in zip(runs.items(), ["-", "--", ":", "-."]):
    axes[0].plot(t, xyz[:, 0], style, label=name)
    axes[1].plot(t, xyz[:, 2], style, label=name)
axes[0].set(xlabel="time [s]", ylabel="x [m]", title="forward position")
axes[1].set(xlabel="time [s]", ylabel="z [m]", title="height (motors off at 1.2 s)")
axes[1].legend(fontsize=7)
for ax in axes:
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(ROOT / "site/img/ch16/quad_cpu_vs_gpu.png")
print("saved site/img/ch16/quad_cpu_vs_gpu.png")
