"""Add a body in the middle of a simulation with spec.recompile (state is kept)."""
import mujoco

XML = """
<mujoco>
  <worldbody>
    <geom type="plane" size="2 2 0.1"/>
    <body name="ball" pos="0 0 1">
      <freejoint name="ball_free"/>
      <geom size="0.1"/>
    </body>
  </worldbody>
</mujoco>
"""
spec = mujoco.MjSpec.from_string(XML)
model = spec.compile()
data = mujoco.MjData(model)

while data.time < 0.3:
    mujoco.mj_step(model, data)
print(f"t={data.time:.2f}  ball z={data.joint('ball_free').qpos[2]:.3f}  vz={data.qvel[2]:.3f}  nq={model.nq}")

# Change the structure: drop a box into the running world
box = spec.worldbody.add_body(name="box", pos=[0.5, 0, 1.0])
box.add_freejoint()
box.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1])

model, data = spec.recompile(model, data)       # returns NEW model and data
print(f"t={data.time:.2f}  ball z={data.joint('ball_free').qpos[2]:.3f}  vz={data.qvel[2]:.3f}  nq={model.nq}")
print("box starts at", data.qpos[7:10])

while data.time < 0.6:
    mujoco.mj_step(model, data)
print(f"t={data.time:.2f}  ball z={data.joint('ball_free').qpos[2]:.3f}  box z={data.qpos[9]:.3f}")
