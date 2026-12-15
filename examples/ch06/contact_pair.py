"""<pair>: an explicit contact between two specific geoms, with its own parameters."""
import mujoco

XML = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1"/>
    <body name="box" pos="0 0 0.2">
      <freejoint/>
      <!-- contype=conaffinity=0: this geom never collides through the bitmask rule -->
      <geom name="box" type="box" size="0.05 0.05 0.05" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  {contact}
</mujoco>
"""
PAIR = '<contact><pair geom1="floor" geom2="box" friction="0.3 0.3 0.005 0.0001 0.0001"/></contact>'

for label, contact in [("without <pair>", ""), ("with <pair>", PAIR)]:
    model = mujoco.MjModel.from_xml_string(XML.format(contact=contact))
    data = mujoco.MjData(model)
    for _ in range(500):
        mujoco.mj_step(model, data)
    print(f"{label:15s}: box z = {data.qpos[2]:7.3f}, ncon = {data.ncon},"
          f" npair = {model.npair}")
print("contact friction from the pair:", data.contact[0].friction)
