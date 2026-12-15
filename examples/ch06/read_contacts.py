"""List the active contacts, get each contact force, and add them up in the world frame."""
import mujoco
import numpy as np

XML = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1"/>
    <body name="box" pos="0 0 0.05" euler="0 0 30">
      <freejoint/>
      <geom name="box" type="box" size="0.1 0.05 0.05" mass="2"/>
      <site name="sole" pos="0 0 -0.05" type="box" size="0.11 0.06 0.01"/>
    </body>
  </worldbody>
  <sensor>
    <touch name="touch" site="sole"/>
  </sensor>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
for _ in range(500):                                       # settle for 1 s
    mujoco.mj_step(model, data)
np.set_printoptions(precision=3, suppress=True)

geom_name = lambda g: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g)
total = np.zeros(3)
print("ncon =", data.ncon)
for i, contact in enumerate(data.contact[:data.ncon]):    # only the first ncon entries are valid
    f6 = np.zeros(6)
    mujoco.mj_contactForce(model, data, i, f6)            # [normal, tangent1, tangent2, torques...]
    frame = contact.frame.reshape(3, 3)                    # rows: normal, tangent1, tangent2 (world)
    f_world = frame.T @ f6[:3]                             # contact frame -> world frame
    # The force acts on geom[1] from geom[0] along the normal (which points from geom[0] to geom[1]).
    total += f_world
    print(f"#{i} {geom_name(contact.geom[0])}->{geom_name(contact.geom[1])}"
          f"  pos {contact.pos}  dist {contact.dist * 1000:6.3f} mm"
          f"  f_contact {f6[:3]}  f_world {f_world}")

print("sum of contact forces (world):", total, "  m*g =", 2 * 9.81)
print("touch sensor                 :", data.sensor("touch").data)
