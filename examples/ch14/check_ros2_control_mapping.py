"""Check that a <ros2_control> block and an MJCF model agree, before going to Ubuntu.

For every ros2_control joint: does MuJoCo have that joint, an actuator driving it,
and is the requested command interface natively supported by that actuator kind?
(Compatibility table from the mujoco_ros2_control hardware-interface docs.)
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco

PKG = Path(__file__).resolve().parent / "simple_arm_description"
NATIVE = {"position": {"position"}, "velocity": {"velocity", "intvelocity"},
          "effort": {"motor"}}  # anything else needs PIDs (pids_config_file)


def actuator_kind(m, a):
    """Recognise what an MJCF shortcut (position, velocity, motor...) compiled into."""
    gain, bias = m.actuator_gainprm[a], m.actuator_biasprm[a]
    if m.actuator_dyntype[a] == mujoco.mjtDyn.mjDYN_INTEGRATOR:
        return "intvelocity"
    if m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_NONE:
        return "motor"
    if bias[1] == -gain[0] and gain[0] != 0:
        return "position"
    if bias[1] == 0 and bias[2] == -gain[0]:
        return "velocity"
    return "general"


model = mujoco.MjModel.from_xml_path(str(PKG / "mjcf" / "scene.xml"))
root = ET.parse(PKG / "urdf" / "simple_arm.urdf.xacro").getroot()
block = root.find("ros2_control")
print("plugin:", block.find("hardware/plugin").text)

for joint in block.findall("joint"):
    name = joint.get("name")
    commands = [c.get("name") for c in joint.findall("command_interface")]
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        print(f"  {name}: NO such joint in the MJCF!")
        continue
    acts = [a for a in range(model.nu)
            if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
            and model.actuator_trnid[a, 0] == jid]
    if not acts:
        print(f"  {name}: joint found but NO actuator drives it")
        continue
    kind = actuator_kind(model, acts[0])
    for cmd in commands:
        ok = "native" if kind in NATIVE.get(cmd, set()) else "needs PID / unsupported"
        print(f"  {name}: actuator '{model.actuator(acts[0]).name}' is {kind}; "
              f"command '{cmd}' -> {ok}")
