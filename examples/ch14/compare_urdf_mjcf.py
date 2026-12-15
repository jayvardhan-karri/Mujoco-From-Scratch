"""Catch drift between the ROS URDF and the MuJoCo MJCF of the same robot."""
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

PKG = Path(__file__).resolve().parent / "simple_arm_description"
urdf = ET.parse(PKG / "urdf" / "simple_arm.urdf").getroot()
model = mujoco.MjModel.from_xml_path(str(PKG / "mjcf" / "scene.xml"))

problems = 0
for joint in urdf.findall("joint"):
    name, jtype = joint.get("name"), joint.get("type")
    if jtype == "fixed":
        continue
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        print(f"{name:10s} MISSING in MJCF")
        problems += 1
        continue
    limit = joint.find("limit")
    urdf_range = np.array([float(limit.get("lower")), float(limit.get("upper"))])
    urdf_effort = float(limit.get("effort"))
    mj_range = model.jnt_range[jid]
    mj_effort = model.jnt_actfrcrange[jid][1]
    ok = np.allclose(urdf_range, mj_range) and np.isclose(urdf_effort, mj_effort)
    problems += not ok
    print(f"{name:10s} range URDF {urdf_range} MJCF {mj_range}  effort {urdf_effort} / {mj_effort}"
          f"  {'OK' if ok else 'MISMATCH'}")

urdf_mass = sum(float(l.find("inertial/mass").get("value")) for l in urdf.findall("link")
                if l.find("inertial") is not None)
print(f"total mass URDF {urdf_mass:.3f} kg, MJCF {model.body_subtreemass[0]:.3f} kg")
print("problems:", problems)
