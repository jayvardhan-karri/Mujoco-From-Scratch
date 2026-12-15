"""Fast ball vs wall: tunnelling, and MuJoCo 4's speculative contacts."""
import mujoco

XML = """
<mujoco>
  <option gravity="0 0 0">
    <flag speculative="{flag}"/>
  </option>
  <worldbody>
    <geom name="wall" type="box" pos="1 0 0" size="0.05 0.5 0.5"/>   <!-- 10 cm thick -->
    <body name="ball">
      <freejoint/>
      <geom type="sphere" size="0.02" mass="0.1"/>
    </body>
  </worldbody>
</mujoco>
"""
print("speed    distance/step   speculative=disable   speculative=enable")
for speed in [5, 10, 20, 40, 80]:
    result = []
    for flag in ["disable", "enable"]:
        model = mujoco.MjModel.from_xml_string(XML.format(flag=flag))
        data = mujoco.MjData(model)
        data.qvel[0] = speed                      # fly along +x towards the wall
        for _ in range(750):                      # 1.5 s
            mujoco.mj_step(model, data)
        result.append("went through" if data.qpos[0] > 1.0 else "stopped")
    step_cm = speed * model.opt.timestep * 100
    print(f"{speed:3d} m/s   {step_cm:5.1f} cm         {result[0]:20s}  {result[1]}")
