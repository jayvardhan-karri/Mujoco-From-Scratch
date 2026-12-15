import time
from pathlib import Path

import mujoco

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"
model = mujoco.MjModel.from_xml_path(str(MENAGERIE / "unitree_go2" / "scene.xml"))
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, 0)    # standing pose (lesson 3.7)

N = 20_000
for func in (mujoco.mj_kinematics, mujoco.mj_forward):
    start = time.perf_counter()
    for _ in range(N):
        func(model, data)
    micro = (time.perf_counter() - start) / N * 1e6
    print(f"{func.__name__:14s} {micro:6.1f} microseconds per call")
