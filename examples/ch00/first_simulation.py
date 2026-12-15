import mujoco

# 1. Describe the world in MJCF (MuJoCo's XML format): one ball, 1 m above the origin.
XML = """
<mujoco>
  <worldbody>
    <body name="ball" pos="0 0 1">
      <freejoint/>
      <geom type="sphere" size="0.1" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""

# 2. Compile the XML into a model, and create the data that holds the changing state.
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)

print(f"timestep = {model.opt.timestep} s, gravity = {model.opt.gravity}")

# 3. Step the simulation for 1 s, printing the height every 0.1 s.
steps_per_print = round(0.1 / model.opt.timestep)    # 0.1 / 0.002 = 50
for i in range(11):
    z = data.qpos[2]                                  # height of the ball's centre
    exact = 1.0 - 0.5 * 9.81 * data.time**2           # free-fall formula
    print(f"t = {data.time:.1f} s   z = {z:7.4f} m   formula = {exact:7.4f} m")
    for _ in range(steps_per_print):
        mujoco.mj_step(model, data)
