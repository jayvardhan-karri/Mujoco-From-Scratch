"""Make a simulation explode on purpose: a stiff spring and a too-large timestep."""
import mujoco

XML = """
<mujoco>
  <option timestep="{dt}">
    <flag autoreset="{autoreset}"/>
  </option>
  <worldbody>
    <body name="mass">
      <joint name="spring" type="slide" axis="1 0 0" stiffness="4000"/>
      <geom type="sphere" size="0.05" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""
# natural frequency sqrt(k/m) = sqrt(4000) = 63 rad/s -> period 0.1 s
for dt in [0.001, 0.01, 0.02, 0.04]:
    model = mujoco.MjModel.from_xml_string(XML.format(dt=dt, autoreset="enable"))
    data = mujoco.MjData(model)
    data.qpos[0] = 0.1                                   # stretch the spring 10 cm
    biggest = 0.0
    for step in range(round(2.0 / dt)):                  # 2 s, counted in STEPS (see below)
        mujoco.mj_step(model, data)
        biggest = max(biggest, abs(data.qpos[0]))
    resets = data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
    print(f"dt = {dt:5.3f} s: largest |x| = {biggest:10.4g} m, bad-QACC warnings = {resets}")

# Without autoreset, the NaNs stay in the state:
model = mujoco.MjModel.from_xml_string(XML.format(dt=0.04, autoreset="disable"))
data = mujoco.MjData(model)
data.qpos[0] = 0.1
for _ in range(50):
    mujoco.mj_step(model, data)
print("autoreset disabled, dt = 0.04: qpos =", data.qpos, " time =", round(data.time, 2))
