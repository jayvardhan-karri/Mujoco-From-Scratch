from pathlib import Path

import mujoco

XML_PATH = Path(__file__).parent / "pendulum.xml"

model = mujoco.MjModel.from_xml_path(str(XML_PATH))   # the description (compiled once)
data = mujoco.MjData(model)                            # the state that changes

print("model is a", type(model).__name__, "| data is a", type(data).__name__)

# Sizes: plain integers stored in the model
print(f"nbody={model.nbody} njnt={model.njnt} ngeom={model.ngeom} "
      f"nq={model.nq} nv={model.nv} nu={model.nu}")

# Model arrays: one row per object
print("body_mass:", model.body_mass)        # one entry per body (body 0 = world)
print("geom_size shape:", model.geom_size.shape)
print("timestep:", model.opt.timestep, " gravity:", model.opt.gravity)

# Data: the current situation
print("before: time =", data.time, " qpos =", data.qpos)
data.qpos[0] = 0.5                            # tilt the pendulum by 0.5 rad
for _ in range(500):                          # 500 steps x 0.002 s = 1 s
    mujoco.mj_step(model, data)
print(f"after:  time = {data.time:.3f}  qpos = {data.qpos}")
print("body_mass after simulating:", model.body_mass)   # unchanged
