"""Drop a ball on the floor and watch MuJoCo's contacts appear."""
import mujoco
import numpy as np

XML = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1"/>
    <body name="ball" pos="0 0 0.5">
      <freejoint/>
      <geom name="ball" type="sphere" size="0.1" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)

print("  time   height   ncon   contact dist (negative = penetration)")
for step in range(1, 1001):
    mujoco.mj_step(model, data)
    if step in (100, 140, 145, 150, 160, 200, 500, 1000):
        dist = data.contact[0].dist if data.ncon else float("nan")
        print(f"{data.time:6.3f}  {data.qpos[2]:7.4f}  {data.ncon:4d}   {dist * 1000:8.3f} mm")

c = data.contact[0]
print("\nthe contact at rest:")
print("  geoms   :", mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom[0]), "+",
      mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom[1]))
print("  position:", np.round(c.pos, 5))
print("  normal  :", c.frame[:3], " (first row of the contact frame)")
print("  dim     :", c.dim, " friction:", c.friction)
