# Chapter 0 quiz: do a 1 kg and a 10 kg ball fall at the same rate?
import mujoco

XML = """
<mujoco>
  <worldbody>
    <body name="light" pos="0 0 1">
      <freejoint/>
      <geom type="sphere" size="0.1" mass="1"/>
    </body>
    <body name="heavy" pos="1 0 1">
      <freejoint/>
      <geom type="sphere" size="0.1" mass="10"/>
    </body>
  </worldbody>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)

for _ in range(250):              # 0.5 s
    mujoco.mj_step(model, data)

# Two free joints -> qpos holds 7 numbers for 'light', then 7 for 'heavy'.
print(f"t = {data.time:.2f} s   light z = {data.qpos[2]:.4f} m   heavy z = {data.qpos[9]:.4f} m")
