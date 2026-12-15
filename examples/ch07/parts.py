"""Two small self-made models used in lesson 7.4: an arm and a two-finger gripper."""
import mujoco

CAPSULE, BOX = mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_BOX


def make_arm():
    """A 3-joint arm with a site called 'wrist' at its tip (site z-axis points forward)."""
    spec = mujoco.MjSpec()
    spec.modelname = "arm"
    base = spec.worldbody.add_body(name="base")
    base.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.08, 0.25, 0], pos=[0, 0, 0.25])
    shoulder = base.add_body(name="shoulder", pos=[0, 0, 0.5])
    shoulder.add_joint(name="yaw", axis=[0, 0, 1])
    shoulder.add_joint(name="pitch", axis=[0, 1, 0])
    shoulder.add_geom(type=CAPSULE, fromto=[0, 0, 0, 0.4, 0, 0], size=[0.04, 0, 0], rgba=[0.3, 0.5, 0.8, 1])
    forearm = shoulder.add_body(name="forearm", pos=[0.4, 0, 0])
    forearm.add_joint(name="elbow", axis=[0, 1, 0])
    forearm.add_geom(type=CAPSULE, fromto=[0, 0, 0, 0.35, 0, 0], size=[0.03, 0, 0], rgba=[0.3, 0.5, 0.8, 1])
    forearm.add_site(name="wrist", pos=[0.35, 0, 0], euler=[0, 90, 0])
    for joint in ["yaw", "pitch", "elbow"]:
        act = spec.add_actuator(name=joint, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_position(kp=100, dampratio=1)
    return spec


def make_gripper():
    """A palm with two sliding fingers that point along the gripper's +z axis."""
    spec = mujoco.MjSpec()
    spec.modelname = "gripper"
    spec.add_material(name="finger_mat", rgba=[0.9, 0.6, 0.1, 1])
    palm = spec.worldbody.add_body(name="palm")
    palm.add_geom(type=BOX, size=[0.03, 0.07, 0.015], pos=[0, 0, 0.015], rgba=[0.3, 0.3, 0.3, 1])
    for side, y in [("left", 0.04), ("right", -0.04)]:
        finger = palm.add_body(name=f"{side}_finger", pos=[0, y, 0.03])
        finger.add_joint(name=f"{side}_slide", type=mujoco.mjtJoint.mjJNT_SLIDE,
                         axis=[0, -1 if y > 0 else 1, 0], range=[0, 0.03])
        finger.add_geom(type=BOX, size=[0.012, 0.008, 0.04], pos=[0, 0, 0.04], material="finger_mat")
        act = spec.add_actuator(name=f"{side}_close", target=f"{side}_slide",
                                trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_position(kp=200, dampratio=1)
    palm.add_site(name="pinch", pos=[0, 0, 0.08])
    return spec
