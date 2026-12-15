"""Loading a ROS URDF straight into MuJoCo: what happens with package:// mesh paths."""
from pathlib import Path

import mujoco

URDF = Path(__file__).resolve().parent / "simple_arm_description" / "urdf" / "simple_arm.urdf"
text = URDF.read_text()
print([line.strip() for line in text.splitlines() if "package://" in line])

try:
    mujoco.MjModel.from_xml_path(str(URDF))
except ValueError as e:
    print("ValueError:", e)
