"""Rough terrain without recompiling: refill hfield_data each episode and drop a lander."""
from pathlib import Path

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter
from snapshot import snapshot, IMG_DIR

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "hfield_landing.xml"))
data = mujoco.MjData(model)
nrow, ncol = model.hfield_nrow[0], model.hfield_ncol[0]
up = np.array([0.0, 0.0, 1.0])

for seed in range(4):
    rng = np.random.default_rng(seed)
    bumps = gaussian_filter(rng.random((nrow, ncol)), sigma=2.5)        # rough, smoothed noise
    bumps = (bumps - bumps.min()) / (bumps.max() - bumps.min())         # YOU must keep it in 0..1
    model.hfield_data[:] = bumps.ravel()                                # physics sees it immediately

    mujoco.mj_resetData(model, data)
    while data.time < 2.0:
        mujoco.mj_step(model, data)
    body_z_axis = data.body("lander").xmat.reshape(3, 3)[:, 2]          # lander's "up" in world frame
    tilt = np.degrees(np.arccos(np.clip(body_z_axis @ up, -1, 1)))
    print(f"terrain seed {seed}: lander tilt after landing = {tilt:4.1f} deg, "
          f"height = {data.body('lander').xpos[2]:.3f} m")

snapshot(model, data, IMG_DIR / "ch08" / "hfield_landing.png", lookat=data.body("lander").xpos,
         distance=1.6, azimuth=135, elevation=-20)    # a new Renderer uploads the current terrain
