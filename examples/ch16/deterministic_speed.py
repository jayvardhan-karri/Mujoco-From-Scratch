"""Lesson 16.6: what does m.opt.deterministic cost? Go2 (scene_mjx.xml) dropped, 2048 worlds.

Runs the same 200 steps twice per setting and checks whether the two runs are bit-identical.
Note: one graph holds only 10 steps. In deterministic mode every launch keeps its own scratch
memory inside a CUDA graph; a first version that captured 100 steps ran out of GPU memory.
Run:  .venv\\Scripts\\python.exe tools\\run_heavy.py examples\\ch16\\deterministic_speed.py
"""
import mujoco
import numpy as np
import warp as wp

import gpu_utils as gu
mjw = gu.mjw

NWORLD = 2048
mjm = mujoco.MjModel.from_xml_path(str(gu.MENAGERIE / "unitree_go2" / "scene_mjx.xml"))
qpos = np.tile(mjm.key_qpos[0], (NWORLD, 1))
qpos[:, 7:] += np.random.default_rng(0).uniform(-0.3, 0.3, (NWORLD, 12))
qpos[:, 2] += 0.1                                          # dropped: plenty of impacts

for name in ("NONE", "ALL"):
    finals = []
    for run in range(2):
        before = wp.get_mempool_used_mem_current("cuda:0")
        m, d = gu.make_batch(mjm, NWORLD, nconmax=32, njmax=192, keyframe=0)
        m.opt.warn_overflow = 0
        m.opt.deterministic = int(getattr(mjw.DeterminismType, name))
        d.qpos.assign(qpos)
        graph = gu.capture(m, d, nsub=10)
        sec = gu.timed(lambda: wp.capture_launch(graph), repeat=20)    # 20 x 10 steps
        finals.append(d.qpos.numpy())
        mb = (wp.get_mempool_used_mem_current("cuda:0") - before) / 2**20
        del m, d, graph
    diff = np.abs(finals[0] - finals[1]).max()
    print(f"deterministic={name:4s}: {NWORLD * 10 / sec / 1e6:.2f} M steps/s, {mb:.0f} MB with the graph, "
          f"largest difference between two identical runs: {diff:.1e}")
