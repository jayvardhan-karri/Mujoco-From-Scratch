"""MuJoCo 4.0 speculative contacts: stop fast objects tunnelling through thin walls.

A 2 cm ball flies at 40 m/s toward a 4 mm thick wall. With a 2 ms timestep it moves
8 cm per step, so it can jump from one side of the wall to the other between two steps.
"""
import mujoco

XML = """
<mujoco>
  <option timestep="0.002" gravity="0 0 0">
    <flag speculative="{flag}"/>
  </option>
  <worldbody>
    <geom name="wall" type="box" pos="1 0 0" size=".002 .5 .5"/>
    <body name="ball"><freejoint/><geom type="sphere" size=".01" mass=".01"/></body>
  </worldbody>
</mujoco>
"""

for flag in ["disable", "enable"]:
    model = mujoco.MjModel.from_xml_string(XML.format(flag=flag))
    data = mujoco.MjData(model)
    data.qvel[0] = 40.0                      # 40 m/s along +x, toward the wall
    while data.time < 0.1:
        mujoco.mj_step(model, data)
    x = data.qpos[0]
    side = "PASSED THROUGH" if x > 1 else "stopped by"
    print(f"speculative={flag:8s} ball x = {x:6.3f} m -> {side} the wall at x = 1")
