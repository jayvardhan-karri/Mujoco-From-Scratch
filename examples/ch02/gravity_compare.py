"""Drop the same ball on Earth and on the Moon, using only <option gravity> (lesson 2.10)."""
import mujoco

TEMPLATE = """
<mujoco>
  <option gravity="0 0 {g}"/>
  <worldbody>
    <body pos="0 0 2"><freejoint/><geom size="0.1"/></body>
  </worldbody>
</mujoco>
"""

for place, g in [("Earth", -9.81), ("Moon", -1.62)]:
    model = mujoco.MjModel.from_xml_string(TEMPLATE.format(g=g))
    data = mujoco.MjData(model)
    while data.time < 0.5:
        mujoco.mj_step(model, data)
    print(f"{place:5s}: after {data.time:.1f} s the ball fell {2 - data.qpos[2]:.3f} m")
