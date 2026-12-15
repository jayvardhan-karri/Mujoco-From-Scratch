from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "joint_zoo.xml"))
data = mujoco.MjData(model)

print(f"nq = {model.nq}, nv = {model.nv}")
print("qpos at start:", data.qpos)
print()
print("joint      type                 qposadr  dofadr")
for j in range(model.njnt):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
    jtype = mujoco.mjtJoint(model.jnt_type[j])      # turn the integer into a readable enum
    print(f"{name:10s} {jtype.name:20s} {model.jnt_qposadr[j]:7d} {model.jnt_dofadr[j]:7d}")
