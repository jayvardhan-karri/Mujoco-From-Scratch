"""URDF (the ROS source of truth) -> MuJoCo model, with MuJoCo-only extras added in code.

1. resolve package:// mesh URIs      2. load the URDF with MjSpec
3. add floor, light, tool site, actuators and sensors   4. compile, test, save
"""
import os
import re
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
URDF = HERE / "simple_arm_description" / "urdf" / "simple_arm.urdf"
# On Ubuntu with ROS you would use ament_index_python instead of this dict:
#   from ament_index_python.packages import get_package_share_directory
#   PACKAGES = {"simple_arm_description": get_package_share_directory("simple_arm_description")}
PACKAGES = {"simple_arm_description": HERE / "simple_arm_description"}


def resolve_package_uris(urdf_text, packages):
    """Replace package://<pkg>/... with absolute paths MuJoCo can open."""
    def repl(match):
        pkg, rest = match.group(1), match.group(2)
        return (Path(packages[pkg]) / rest).resolve().as_posix()
    text = re.sub(r"package://([^/]+)/([^\"']+)", repl, urdf_text)
    return re.sub(r'\smeshdir="[^"]*"', "", text)  # paths are absolute now


spec = mujoco.MjSpec.from_string(resolve_package_uris(URDF.read_text(), PACKAGES))
print("bodies:", [b.name for b in spec.bodies])
print("joints:", [j.name for j in spec.joints])

# --- MuJoCo-only additions (things URDF cannot express) -----------------------
spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.1])
spec.worldbody.add_light(pos=[0, -1, 2], dir=[0, 1, -1])
spec.body("tool0").add_site(name="tool", size=[0.015, 0, 0], rgba=[0.2, 0.8, 0.2, 1])
for joint in spec.joints:
    act = spec.add_actuator(name=joint.name, target=joint.name,
                            trntype=mujoco.mjtTrn.mjTRN_JOINT, ctrlrange=joint.range)
    act.set_to_position(kp=40, dampratio=1)
spec.add_sensor(name="tool_pos", type=mujoco.mjtSensor.mjSENS_FRAMEPOS,
                objtype=mujoco.mjtObj.mjOBJ_SITE, objname="tool")

model = spec.compile()
data = mujoco.MjData(model)
print(f"nq={model.nq} nu={model.nu} actuators={[model.actuator(i).name for i in range(model.nu)]}")
print("effort limits from URDF (jnt_actfrcrange):", model.jnt_actfrcrange.tolist())

data.ctrl[:] = [0.8, -1.2]
while data.time < 2.0:
    mujoco.mj_step(model, data)
print("qpos after 2 s:", np.round(data.qpos, 3), " tool at", np.round(data.sensor("tool_pos").data, 3))

# --- save a copy for inspection, with mesh paths relative to the output file -------
out = HERE / "simple_arm_generated.xml"
xml = spec.to_xml()
for name, pkg_dir in PACKAGES.items():
    absolute = Path(pkg_dir).resolve().as_posix()
    xml = xml.replace(absolute, Path(os.path.relpath(absolute, out.parent)).as_posix())
out.write_text(xml)
print("saved", out.name)
