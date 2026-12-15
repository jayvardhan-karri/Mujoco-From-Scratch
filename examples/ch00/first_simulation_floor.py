import mujoco

# The same ball, plus a floor: a plane geom attached directly to the world.
XML = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1"/>
    <body name="ball" pos="0 0 1">
      <freejoint/>
      <geom type="sphere" size="0.1" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)

steps_per_print = round(0.1 / model.opt.timestep)
for i in range(11):
    z = data.qpos[2]
    vz = data.qvel[2]                                 # vertical velocity
    print(f"t = {data.time:.1f} s   z = {z:7.4f} m   vz = {vz:7.4f} m/s   contacts = {data.ncon}")
    for _ in range(steps_per_print):
        mujoco.mj_step(model, data)
