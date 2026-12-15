"""Is "disc" an MJCF geom type? Let's ask MuJoCo 4.1 (lesson 2.3)."""
import mujoco

XML = '<mujoco><worldbody><geom type="disc" size="0.1"/></worldbody></mujoco>'
try:
    mujoco.MjModel.from_xml_string(XML)
except ValueError as err:
    print("MJCF says:", str(err).strip())

for name in ["mjGEOM_PLANE", "mjGEOM_BOX", "mjGEOM_MESH", "mjGEOM_ARROW", "mjGEOM_DISC"]:
    print(f"{name:14s} = {int(getattr(mujoco.mjtGeom, name))}")
