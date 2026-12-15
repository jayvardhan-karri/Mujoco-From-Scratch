"""MjvOption as scene_option: contacts, forces, transparency, frames and inertia on the landed drone.

Writes site/img/ch17/scene_options.png.
"""
import mediapy
import mujoco
import numpy as np

import dronescene as ds
from nbrender import Shots, label

VIS = mujoco.mjtVisFlag
model, data = ds.load_world()
mujoco.mj_resetData(model, data)                 # qpos0: the drone standing on its legs
for _ in range(500):                             # motors off, let it settle for 1 s
    mujoco.mj_step(model, data)
model.vis.map.force = 0.1                        # longer force arrows (default 0.005)
scale = model.vis.scale                          # sizes are multiples of model.stat.meansize
scale.framelength, scale.framewidth, scale.forcewidth, scale.com = 0.35, 0.02, 0.02, 0.1

cam = mujoco.MjvCamera()                         # a free camera close to the drone
cam.lookat[:] = data.body("quad").xpos
cam.distance, cam.azimuth, cam.elevation = 0.8, 150.0, -25.0

contacts = mujoco.MjvOption()
contacts.flags[VIS.mjVIS_CONTACTPOINT] = contacts.flags[VIS.mjVIS_CONTACTFORCE] = True
contacts.flags[VIS.mjVIS_TRANSPARENT] = True     # see the contacts through the body
frames = mujoco.MjvOption()
frames.frame = mujoco.mjtFrame.mjFRAME_SITE      # x/y/z axes of every visible site...
frames.sitegroup[5] = True                       # ...and our sites live in group 5
frames.label = mujoco.mjtLabel.mjLABEL_SITE
inertia = mujoco.MjvOption()
inertia.flags[VIS.mjVIS_INERTIA] = inertia.flags[VIS.mjVIS_COM] = True
inertia.geomgroup[1] = False                     # hide the propeller discs

with Shots(model, height=300, width=400) as shots:
    tiles = [label(shots.rgb(data, cam, opt), name) for name, opt in
             [("defaults", None), ("contacts + forces, transparent", contacts),
              ("site frames + labels", frames), ("inertia box + centre of mass", inertia)]]
f6, normal = np.zeros(6), 0.0
for i in range(data.ncon):                       # normal force of each contact (lesson 5.x style)
    mujoco.mj_contactForce(model, data, i, f6)
    normal += f6[0]
print(f"{data.ncon} contacts, total normal force {normal:.2f} N, "
      f"weight {ds.ql.total_mass(model) * 9.81:.2f} N")
mediapy.write_image(ds.IMG / "scene_options.png", np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
