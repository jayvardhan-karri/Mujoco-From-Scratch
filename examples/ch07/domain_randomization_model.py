"""The fast alternative: compile once, then change numbers in MjModel directly."""
import time
from pathlib import Path

import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "slope.xml"))
data = mujoco.MjData(model)
geom_id = model.geom("box_geom").id
rng = np.random.default_rng(seed=7)

tic = time.perf_counter()
for i in range(4):
    model.geom_friction[geom_id, 0] = rng.uniform(0.1, 0.6)  # a parameter change only
    mujoco.mj_resetData(model, data)                          # back to the initial state
    start = data.qpos[:3].copy()
    while data.time < 1.0:
        mujoco.mj_step(model, data)
    slid = np.linalg.norm(data.qpos[:3] - start)
    print(f"friction {model.geom_friction[geom_id, 0]:.2f} -> slid {slid:.3f} m")
print(f"4 episodes took {time.perf_counter() - tic:.3f} s, with no recompiling")
