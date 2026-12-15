"""Lesson 16.7: broken worlds among 4096 - find them, repair them, keep the others running.

Two classic bugs:
  1. a policy outputs NaN motor commands   -> CPU MuJoCo warns; MuJoCo Warp clamps them silently
  2. a randomization draws masses from a normal distribution, a few come out negative
     -> those worlds blow up; MuJoCo Warp flags them in d.overflow (BADQACC) and keeps going
Run:  .venv\\Scripts\\python.exe tools\\run_heavy.py examples\\ch16\\nan_watch.py
"""
import mujoco
import numpy as np
import warp as wp

import gpu_utils as gu
mjw = gu.mjw

NWORLD, HOVER = 4096, 2.241585
mjm = mujoco.MjModel.from_xml_path(str(gu.QUAD_XML))
quad = mjm.body("quad").id

# --- bug 1 on the CPU and on the GPU: NaN in ctrl
mjd = mujoco.MjData(mjm)
mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
mjd.ctrl[0] = np.nan
mujoco.mj_step(mjm, mjd)
print(f"CPU, NaN ctrl: BADCTRL warnings = {mjd.warning[mujoco.mjtWarning.mjWARN_BADCTRL].number}, "
      f"ctrl is now {mjd.ctrl}")
m, d = gu.make_batch(mjm, NWORLD, keyframe=0, batch_fields=("body_mass", "body_inertia", "body_subtreemass"))
ctrl = np.full((NWORLD, 4), HOVER)
ctrl[7, 0] = np.nan
d.ctrl.assign(ctrl)
for _ in range(50):
    mjw.step(m, d)
print(f"GPU, NaN ctrl in world 7: overflow flag = {d.overflow.numpy()[7]}, "
      f"z = {d.qpos.numpy()[7, 2]:.4f} (others {d.qpos.numpy()[8, 2]:.4f}) -> silently clamped")

# --- bug 2: per-world mass ~ Normal(1, 0.4) times nominal; a few draws are negative
mjw.reset_data_keyframe(m, d, 0)
rng = np.random.default_rng(0)
scale = rng.normal(1.0, 0.4, NWORLD)
print(f"\nnegative mass scales drawn: {(scale <= 0).sum()} worlds")


def upload(scale):
    mass, inertia = m.body_mass.numpy(), m.body_inertia.numpy()
    mass[:, quad] = mjm.body_mass[quad] * scale
    inertia[:, quad] = mjm.body_inertia[quad] * scale[:, None]
    m.body_mass.assign(mass)
    m.body_inertia.assign(inertia)
    mjw.set_const(m, d)


upload(scale)
reset = gu.Resetter(m, d, key=0)
physics = gu.capture(m, d, nsub=2)
BAD = int(mjw.OverflowType.BADQACC)
for k in range(1, 101):                                     # 100 control steps = 0.4 s
    d.ctrl.assign(np.full((NWORLD, 4), HOVER))
    wp.capture_launch(physics)
    if k % 25:
        continue                                            # check 10 times per second
    qpos, flags = d.qpos.numpy(), d.overflow.numpy()
    broken = ~np.isfinite(qpos).all(axis=1) | (flags & BAD != 0)
    print(f"step {k:3d}: {broken.sum()} broken worlds (NaN qpos: {(~np.isfinite(qpos).all(axis=1)).sum()}, "
          f"BADQACC flag: {(flags & BAD != 0).sum()}), healthy worlds all finite: "
          f"{np.isfinite(qpos[~broken]).all()}")
    if broken.any():
        print(f"  broken worlds had mass scales {np.round(scale[broken][:5], 2)} ...")
        scale[broken] = np.clip(rng.normal(1.0, 0.4, broken.sum()), 0.5, 1.5)   # repair the cause
        upload(scale)
        reset(broken, np.tile(mjm.key_qpos[0], (NWORLD, 1)))   # reset also clears their flags
print(f"after 0.4 s: all finite = {np.isfinite(d.qpos.numpy()).all()}, "
      f"flags set: {(d.overflow.numpy() != 0).sum()}")
