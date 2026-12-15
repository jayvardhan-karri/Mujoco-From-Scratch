"""A typical mujoco-py script (MuJoCo 2.0 era), ported line by line to `import mujoco`."""
import mujoco
import numpy as np

try:
    import mujoco_py  # noqa: F401  -- the old OpenAI bindings
except ModuleNotFoundError as e:
    print("import mujoco_py ->", e)

XML = """
<mujoco>
  <worldbody>
    <body name="box" pos="0 0 .5">
      <joint name="slide" type="slide" axis="1 0 0"/>
      <geom type="box" size=".1 .1 .1" mass="1"/>
    </body>
  </worldbody>
  <actuator><motor name="push" joint="slide"/></actuator>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(XML)     # mujoco_py.load_model_from_xml(XML)
data = mujoco.MjData(model)                      # sim = mujoco_py.MjSim(model)

data.ctrl[:] = 0.5                               # sim.data.ctrl[:] = 0.5
for _ in range(1000):
    mujoco.mj_step(model, data)                  # sim.step()
print("qpos:", np.round(data.qpos, 4), " box x:", round(data.body("box").xpos[0], 4))
#                                                  sim.data.get_body_xpos("box")

spec = mujoco.mjtState.mjSTATE_FULLPHYSICS       # state = sim.get_state()
state = np.empty(mujoco.mj_stateSize(model, spec))
mujoco.mj_getState(model, data, state, spec)

mujoco.mj_resetData(model, data)                 # sim.reset()
print("after reset, t =", data.time)

mujoco.mj_setState(model, data, state, spec)     # sim.set_state(state)
mujoco.mj_forward(model, data)                   # sim.forward()
print("restored, t =", round(data.time, 3), " qpos:", np.round(data.qpos, 4))
