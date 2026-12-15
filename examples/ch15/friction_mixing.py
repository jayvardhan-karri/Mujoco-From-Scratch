"""MuJoCo 4.1: global <option fricmix=...> decides how two geoms' frictions combine.

A slippery box (friction 0.1) sits on a grippy 20-degree ramp (friction 1.0).
tan(20 deg) = 0.36, so the box slides only if the COMBINED friction is below 0.36.
"""
import mujoco
import numpy as np

XML = """
<mujoco>
  <option fricmix="{mix}"/>
  <worldbody>
    <frame euler="0 20 0">   <!-- tilt ramp and box together -->
      <geom name="ramp" type="box" size="2 1 .05" friction="1.0"/>
      <body name="box" pos="0 0 .15"><freejoint/>
        <geom type="box" size=".1 .1 .1" friction="0.1" mass="1"/>
      </body>
    </frame>
  </worldbody>
</mujoco>
"""

print("tan(20 deg) =", round(np.tan(np.radians(20)), 3))
for mix in ["max", "geometric", "min"]:
    model = mujoco.MjModel.from_xml_string(XML.format(mix=mix))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    start = data.body("box").xpos.copy()
    while data.time < 1.0:
        mujoco.mj_step(model, data)
    moved = np.linalg.norm(data.body("box").xpos - start)
    print(f"fricmix={mix:9s} (opt.fricmix={model.opt.fricmix})  box slid {moved:.3f} m in 1 s")
