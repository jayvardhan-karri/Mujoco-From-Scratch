# Which MuJoCo reads update by themselves, and which are frozen snapshots?
import mujoco

XML = """
<mujoco>
  <worldbody>
    <body name="ball" pos="0 0 1">
      <freejoint/>
      <geom type="sphere" size="0.1"/>
    </body>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)

z = data.qpos[2]                 # ONE element -> a plain number (a snapshot)
pos = data.qpos[0:3]             # a slice -> a view into data.qpos
pos_copy = data.qpos[0:3].copy() # a slice, copied -> a snapshot
xpos = data.body("ball").xpos    # named access also returns a view (lesson 3.4)

for _ in range(250):             # simulate 0.5 s
    mujoco.mj_step(model, data)

print(f"z        = {z}   (number taken before stepping: unchanged)")
print(f"pos      = {pos}   (view: follows the simulation)")
print(f"pos_copy = {pos_copy}   (copy: unchanged)")
print(f"xpos     = {xpos}   (view of data.xpos)")
