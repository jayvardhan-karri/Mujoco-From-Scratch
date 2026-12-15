"""How many numbers does each joint type add to qpos (nq) and qvel (nv)? (lesson 2.6)"""
import mujoco

TEMPLATE = '<mujoco><worldbody><body>{joints}<geom size="0.1"/></body></worldbody></mujoco>'

for joints in ['',
               '<joint type="hinge"/>',
               '<joint type="slide"/>',
               '<joint type="ball"/>',
               '<joint type="free"/>',
               '<freejoint/>',
               '<joint type="hinge"/><joint type="slide"/>']:
    model = mujoco.MjModel.from_xml_string(TEMPLATE.format(joints=joints))
    label = joints or "(no joint)"
    print(f"{label:42s} nq = {model.nq}  nv = {model.nv}  qpos0 = {model.qpos0}")
