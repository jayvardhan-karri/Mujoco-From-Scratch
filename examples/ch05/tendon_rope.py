"""A limited spatial tendon behaves like a rope; a pull-only spring like a bungee cord."""
import mujoco
import numpy as np

XML = """
<mujoco>
  <worldbody>
    <site name="anchor" pos="0 0 2"/>
    <body name="ball" pos="0.3 0 1.8">
      <freejoint/>
      <geom type="sphere" size="0.05" mass="1"/>
      <site name="hook"/>
    </body>
  </worldbody>
  <tendon>
    <spatial name="rope" limited="true" range="0 0.5">
      <site site="anchor"/>
      <site site="hook"/>
    </spatial>
  </tendon>
</mujoco>
"""
BUNGEE = '<spatial name="rope" stiffness="200" damping="2" springlength="0 0.5">'


def drop(xml, label):
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    longest = 0.0
    for step in range(2000):                     # 4 s
        mujoco.mj_step(model, data)
        longest = max(longest, data.ten_length[0])
        if step % 500 == 499:
            print(f"  {label} t={data.time:.1f} s: length {data.ten_length[0]:.3f} m")
    print(f"  {label} longest length {longest:.3f} m")


print("rope (limited tendon, range 0..0.5 m):")
drop(XML, "rope  ")
print("bungee (pull-only spring, springlength '0 0.5'):")
drop(XML.replace('<spatial name="rope" limited="true" range="0 0.5">', BUNGEE), "bungee")
