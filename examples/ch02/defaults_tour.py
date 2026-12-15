"""Which values did MuJoCo fill in that we never wrote? (lesson 2.2)"""
import mujoco

XML = """
<mujoco>
  <worldbody>
    <body>
      <freejoint/>
      <geom size="0.1"/>
    </body>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)

print("geom type:    ", mujoco.mjtGeom(model.geom_type[0]).name)
print("geom size:    ", model.geom_size[0])
print("geom rgba:    ", model.geom_rgba[0])
print("geom friction:", model.geom_friction[0])
print("body pos:     ", model.body_pos[1])
print("body quat:    ", model.body_quat[1])
print("body mass:    ", model.body_mass[1], "kg")
