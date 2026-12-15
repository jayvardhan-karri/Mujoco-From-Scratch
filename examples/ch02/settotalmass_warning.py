"""settotalmass still works in MuJoCo 4.1, but it is deprecated (lesson 2.7)."""
import mujoco

XML = """
<mujoco>
  <compiler settotalmass="5"/>
  <worldbody>
    <body><freejoint/><geom size="0.1"/></body>
    <body pos="1 0 0"><freejoint/><geom size="0.1" mass="3"/></body>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
print("body masses:", model.body_mass, " total:", model.body_mass.sum())
