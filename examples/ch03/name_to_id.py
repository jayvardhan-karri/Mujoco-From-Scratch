from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "double_pendulum.xml"))

# The low-level functions: you must say WHAT KIND of object the name belongs to
elbow_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "elbow")
tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")
print("elbow joint id:", elbow_id, " tip site id:", tip_id)
print("joint 0 is called:", mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, 0))

# Unknown names and ids do NOT raise errors here:
print("typo 'elbw':", mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "elbw"))
print("joint 7 name:", mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, 7))

# List every body by looping over ids
for i in range(model.nbody):
    print(f"body {i}: {model.body(i).name}")
