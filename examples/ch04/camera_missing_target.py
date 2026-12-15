"""A targetbody camera without a target compiles, but never turns."""
import mujoco

XML = """
<mujoco>
  <worldbody>
    <body name="ball" pos="1 1 0.1">
      <freejoint/>
      <geom type="sphere" size="0.1"/>
    </body>
    <camera name="forgot" pos="0 -2 1" mode="targetbody"/>
    <camera name="correct" pos="0 -2 1" mode="targetbody" target="ball"/>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

for name in ["forgot", "correct"]:
    # A camera looks along its -Z axis: the 3rd column of xmat, negated.
    view_dir = -data.cam(name).xmat.reshape(3, 3)[:, 2]
    print(f"{name:<8} target body id = {model.cam_targetbodyid[model.camera(name).id]:2d}, "
          f"looking along {view_dir.round(2)}")
