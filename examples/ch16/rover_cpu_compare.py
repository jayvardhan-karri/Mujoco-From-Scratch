"""Lesson 16.4: do rover.xml and rover_gpu.xml drive the same? 6 s at full torque on the CPU."""
from pathlib import Path

import mujoco

HERE = Path(__file__).resolve().parent
for name in ("rover.xml", "rover_gpu.xml"):
    m = mujoco.MjModel.from_xml_path(str(HERE / name))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)                 # keyframe "drive": all wheels at 1 N m
    line = f"{name:14s} mass {m.body_subtreemass[1]:.1f} kg"
    for _ in range(3):
        mujoco.mj_step(m, d, nstep=1000)                 # 2 s
        line += f" | t={d.time:.0f} s x={d.qpos[0]:6.3f} y={d.qpos[1]:6.3f}"
    print(line)
