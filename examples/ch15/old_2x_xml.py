"""MuJoCo 2.x-era XML (as in old gym/dm_control models) under MuJoCo 4.1."""
import mujoco

GYM_STYLE = """
<mujoco model="old_style">
  <compiler angle="degree" coordinate="local" inertiafromgeom="true"/>
  <option integrator="RK4" timestep="0.01"/>
  <default>
    <joint limited="true" armature="1" damping="1"/>
    <motor ctrllimited="true" ctrlrange="-1 1"/>
  </default>
  <worldbody>
    <body name="torso" pos="0 0 .5">
      <joint name="root" type="free" limited="false"/>
      <geom type="sphere" size=".1"/>
      <body name="leg">
        <joint name="hip" type="hinge" range="-30 30"/>
        <geom type="capsule" fromto="0 0 0 .2 0 0" size=".04"/>
      </body>
    </body>
  </worldbody>
  <actuator><motor joint="hip" gear="150"/></actuator>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(GYM_STYLE)
print(f"gym-style model loads: nq={model.nq}, hip range (rad) = {model.jnt_range[1].round(3)}")

for label, xml in [
    ("coordinate='global'", "<mujoco><compiler coordinate='global'/><worldbody/></mujoco>"),
    ("option collision='all'", "<mujoco><option collision='all'/><worldbody/></mujoco>"),
]:
    try:
        mujoco.MjModel.from_xml_string(xml)
    except ValueError as e:
        print(f"{label:24s} -> {str(e).splitlines()[0]}")
