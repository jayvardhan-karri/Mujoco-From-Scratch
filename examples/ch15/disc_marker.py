"""MuJoCo 4.1's mjGEOM_DISC: a flat, double-sided disc or ring for DRAWING (not physics).

Here it marks a drone landing pad: rings drawn into the renderer's scene each frame.
"""
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

XML = """
<mujoco>
  <visual><headlight ambient=".4 .4 .4"/></visual>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
    <geom type="plane" size="2 2 .1" rgba=".25 .3 .35 1"/>
    <body name="crate" pos="0.6 0.4 0.1"><freejoint/><geom type="box" size=".1 .1 .1" rgba=".8 .5 .2 1"/></body>
  </worldbody>
</mujoco>
"""

# 1) disc is NOT a geom type you can write in XML ...
try:
    mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="disc" size=".5 .2 0"/></worldbody></mujoco>')
except ValueError as e:
    print("XML geom type='disc' ->", str(e).splitlines()[0])

# 2) ... it is a visual-only shape you add to a scene (size = [outer radius, inner radius, 0])
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

rings = [(0.50, 0.42, [1, 1, 1, 1]), (0.30, 0.22, [1, .8, 0, 1]), (0.10, 0.0, [1, .2, .2, 1])]
cam = mujoco.MjvCamera()
cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [0.1, 0.1, 0], 2.2, 120, -40

with mujoco.Renderer(model, height=360, width=480) as renderer:
    renderer.update_scene(data, camera=cam)
    for r_out, r_in, rgba in rings:
        scn = renderer.scene
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], type=mujoco.mjtGeom.mjGEOM_DISC,
                            size=[r_out, r_in, 0], pos=[0, 0, 0.002],
                            mat=np.eye(3).ravel(), rgba=np.array(rgba, dtype=np.float32))
        scn.ngeom += 1
    image = renderer.render()

out = Path(__file__).resolve().parents[2] / "site" / "img" / "ch15" / "disc_landing_pad.png"
Image.fromarray(image).save(out)
print("drew", len(rings), "discs; saved", out.name)
