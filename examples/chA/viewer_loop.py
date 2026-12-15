"""The passive-viewer loop from the API cheat sheet: your loop, MuJoCo's window."""
import time

import mujoco
import mujoco.viewer

XML = """
<mujoco>
  <worldbody>
    <light pos="0 0 3"/>
    <geom type="plane" size="2 2 .1"/>
    <body pos="0 0 1"><freejoint/><geom type="box" size=".1 .1 .1" rgba=".8 .3 .2 1"/></body>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running() and data.time < 10:
        start = time.time()
        mujoco.mj_step(model, data)
        viewer.sync()                                   # push the new state to the window
        time.sleep(max(0.0, model.opt.timestep - (time.time() - start)))  # ~real time
print("done at t =", round(data.time, 3))
