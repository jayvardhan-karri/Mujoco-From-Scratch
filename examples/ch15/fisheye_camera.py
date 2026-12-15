"""MuJoCo 4.1 fisheye cameras: the model side works today; check which renderer draws them."""
import mujoco
import numpy as np

XML = """
<mujoco>
  <worldbody>
    <light pos="0 0 4" dir="0 0 -1" directional="true"/>
    <geom type="plane" size="5 5 .1" rgba=".3 .35 .4 1"/>
    <geom type="box" pos="1.5 -0.8 .5" size=".15 .15 .5" rgba=".9 .3 .2 1"/>
    <geom type="box" pos="1.5 0.8 .5" size=".15 .15 .5" rgba=".2 .7 .3 1"/>
    <!-- same pose, looking along +x like an FPV drone camera -->
    <camera name="pinhole" pos="0 0 .6" xyaxes="0 -1 0 0 0 1" fovy="90"/>
    <camera name="fisheye" pos="0 0 .6" xyaxes="0 -1 0 0 0 1" fovy="90"
            projection="fisheye" distortion="0.02 -0.01 0 0"/>
  </worldbody>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
for cam in range(model.ncam):
    proj = mujoco.mjtProjection(int(model.cam_projection[cam]))
    print(f"{model.camera(cam).name:8s} {proj.name:18s} distortion={model.cam_distortion[cam][:4]}")

# 1) The classic OpenGL renderer: does it draw the two cameras differently?
with mujoco.Renderer(model, 240, 320) as r:
    r.update_scene(data, camera="pinhole")
    a = r.render().copy()
    r.update_scene(data, camera="fisheye")
    b = r.render().copy()
print("classic renderer: images identical ->", np.array_equal(a, b))

# 2) The MuJoCo Warp batch renderer (needs an NVIDIA GPU + mujoco-warp)
try:
    import mujoco_warp as mjw
    mjw.put_model(model)
    print("mujoco_warp accepted the fisheye camera")
except Exception as e:
    print("mujoco_warp:", type(e).__name__, e)
