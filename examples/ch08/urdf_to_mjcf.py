"""URDF -> MjSpec -> add what URDF can't express (actuators, sensors, a scene) -> MJCF file."""
from pathlib import Path

import mujoco
import numpy as np
from snapshot import snapshot, IMG_DIR

HERE = Path(__file__).parent
spec = mujoco.MjSpec.from_file(str(HERE / "urdf" / "two_link_keepvisual.urdf"))

# 1. Actuators: one position servo per joint, force limits taken from the URDF effort limits
for joint in spec.joints:
    act = spec.add_actuator(name=f"{joint.name}_servo", target=joint.name,
                            trntype=mujoco.mjtTrn.mjTRN_JOINT)
    act.set_to_position(kp=50, dampratio=1)
    act.forcerange = joint.actfrcrange
    act.ctrlrange = joint.range

# 2. A tool site and a sensor on it
spec.body("forearm").add_site(name="tool", pos=[0, 0, 0.3], size=[0.02, 0, 0])
spec.add_sensor(name="tool_pos", type=mujoco.mjtSensor.mjSENS_FRAMEPOS,
                objtype=mujoco.mjtObj.mjOBJ_SITE, objname="tool")

# 3. A floor and a light (a URDF describes a robot, never a world)
spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.1],
                        rgba=[0.8, 0.8, 0.8, 1])
spec.worldbody.add_light(pos=[0, -1, 2], dir=[0, 0.5, -1])


def try_reach(model, target=(0.6, 1.2)):
    data = mujoco.MjData(model)
    data.ctrl[:] = target                          # shoulder, elbow targets (rad)
    while data.time < 3.0:
        mujoco.mj_step(model, data)
    print(f"  joint angles {np.round(data.qpos, 3)}, servo forces {np.round(data.actuator_force, 1)},"
          f" contacts {data.ncon}")
    return data


print("before the fix:")
try_reach(spec.compile())

# 4. The fix: the base cylinder and the upper-arm box overlap at the shoulder. Don't let them collide.
spec.add_exclude(bodyname1="base_link", bodyname2="upper_arm")

out = HERE / "urdf" / "two_link_robot.xml"
out.write_text(spec.to_xml())
print("after the fix (loaded from", out.name + "):")
model = mujoco.MjModel.from_xml_path(str(out))
data = try_reach(model)
print("  tool at", np.round(data.sensor("tool_pos").data, 3))
snapshot(model, data, IMG_DIR / "ch08" / "urdf_two_link.png", lookat=[0.2, 0, 0.35], distance=1.4,
         azimuth=90, elevation=-10)
