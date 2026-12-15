"""Lesson 16.7: what happens when the contact or constraint buffers are too small.

256 Go2 robots (Menagerie's GPU-friendly scene_mjx.xml) start standing with random leg
poses, servos holding 'home', for 1 s. Four buffer settings for mjw.make_data are compared.
Run:  .venv\\Scripts\\python.exe tools\\run_heavy.py examples\\ch16\\contact_overflow.py
"""
import mujoco
import numpy as np

import gpu_utils as gu
mjw = gu.mjw

NWORLD = 256
mjm = mujoco.MjModel.from_xml_path(str(gu.MENAGERIE / "unitree_go2" / "scene_mjx.xml"))
rng = np.random.default_rng(7)
qpos = np.tile(mjm.key_qpos[0], (NWORLD, 1))
qpos[:, 7:] += rng.uniform(-0.2, 0.2, (NWORLD, 12))
FLAGS = {int(f): f.name for f in (mjw.OverflowType.NEFC, mjw.OverflowType.BROADPHASE,
                                  mjw.OverflowType.NARROWPHASE)}

for nconmax, njmax in [(32, 192), (None, None), (2, 192), (32, 8)]:
    print(f"\n--- make_data(nworld={NWORLD}, nconmax={nconmax}, njmax={njmax})")
    m, d = gu.make_batch(mjm, NWORLD, nconmax=nconmax, njmax=njmax, keyframe=0)
    print(f"buffers: naconmax = {d.naconmax} contacts in total ({d.naconmax // NWORLD} per world), "
          f"njmax = {d.njmax} rows per world")
    m.opt.warn_overflow = int(mjw.OverflowType.NEFC | mjw.OverflowType.BROADPHASE      # print only
                              | mjw.OverflowType.NARROWPHASE)                           # these three
    d.qpos.assign(qpos)
    mjw.step(m, d)                                       # first step: warnings are printed here
    gu.wp.synchronize()
    m.opt.warn_overflow = 0                              # then quiet (we read the flags instead)
    for _ in range(499):                                 # 1 s
        mjw.step(m, d)
    flags = np.bitwise_or.reduce(d.overflow.numpy())
    z = d.qpos.numpy()[:, 2]
    print(f"contacts now: {d.nacon.numpy()[0]} in total, max rows in a world: {d.nefc.numpy().max()}")
    print(f"overflow flags: {[name for bit, name in FLAGS.items() if flags & bit] or 'none'}")
    print(f"base height after 1 s: mean {z.mean():.3f} m, min {z.min():.3f} m, "
          f"{(z < 0.15).mean() * 100:.0f} % of robots below 15 cm")
