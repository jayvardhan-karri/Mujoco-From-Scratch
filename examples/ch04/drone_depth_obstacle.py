"""Drone corner: use the FPV depth image as a crude obstacle sensor."""
from pathlib import Path

import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "demo_scene.xml"))
data = mujoco.MjData(model)
model.vis.quality.offsamples = 0     # clean segmentation edges (lesson 4.8)

SPEED = 0.5            # m/s, flying straight along +x toward the green cylinder
SAFE_DISTANCE = 0.8    # m: closer than this counts as "obstacle ahead"
floor_id = model.geom("floor").id
cyl_front_x = model.body("green_cyl").pos[0] - model.geom("green_cyl").size[0]

with mujoco.Renderer(model, 120, 160) as renderer:
    while data.time < 3.0:
        data.mocap_pos[0] = [-1.5 + SPEED * data.time, 0.6, 0.45]   # same y as the cylinder
        data.mocap_quat[0] = [1, 0, 0, 0]                          # nose along +x
        mujoco.mj_step(model, data)

        if round(data.time / model.opt.timestep) % 125 == 0:       # every 0.25 s
            renderer.enable_depth_rendering()
            renderer.update_scene(data, camera="fpv")
            depth = renderer.render()
            renderer.enable_segmentation_rendering()               # (switches depth off)
            renderer.update_scene(data, camera="fpv")
            geom_ids = renderer.render()[:, :, 0]

            obstacle = (geom_ids != floor_id) & (geom_ids != -1)    # not floor, not sky
            obstacle[:, :60] = obstacle[:, 100:] = False             # keep a central corridor
            nearest = depth[obstacle].min() if obstacle.any() else np.inf
            naive = depth.min()                                     # includes the floor!
            gap = cyl_front_x - data.cam("fpv").xpos[0]
            warn = "<- OBSTACLE" if nearest < SAFE_DISTANCE else ""
            print(f"t={data.time:.2f}  true gap {gap:4.2f} m  naive min {naive:4.2f} m  "
                  f"obstacle min {nearest:4.2f} m {warn}")
