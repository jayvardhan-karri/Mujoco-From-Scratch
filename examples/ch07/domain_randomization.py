"""Domain randomization: N copies of a model with random mass and friction."""
from pathlib import Path

import mujoco
import numpy as np

base = mujoco.MjSpec.from_file(str(Path(__file__).parent / "slope.xml"))
rng = np.random.default_rng(seed=42)       # seeded: same "random" variants every run

print("variant   mass  friction  slid (m)")
for i in range(6):
    spec = base.copy()                      # never edit the base spec itself
    geom = spec.geom("box_geom")
    geom.mass = rng.uniform(0.5, 2.0)
    geom.friction[0] = rng.uniform(0.1, 0.6)    # sliding friction coefficient

    model = spec.compile()
    data = mujoco.MjData(model)
    start = data.joint("box_free").qpos[:3].copy()
    while data.time < 1.0:
        mujoco.mj_step(model, data)
    slid = np.linalg.norm(data.joint("box_free").qpos[:3] - start)
    print(f"{i:7d} {geom.mass:6.2f} {geom.friction[0]:9.2f} {slid:9.3f}")

print(f"tan(20 deg) = {np.tan(np.radians(20)):.3f}")
