"""Grasping helpers for lessons 10.6 and 10.7.

make_scene(...)   Panda + one free object on the floor (+ optional stronger gripper)
move_ee(...)      IK + minimum-jerk joint motion of the 'ee' site, with a gripper command
finger_forces(...) normal contact force between the object and each finger (N)
is_grasped(...)   True if both fingers touch the object
"""
import mujoco
import numpy as np

from ik import solve_ik
from panda_utils import panda_spec

DOWN = np.array([0.0, 1.0, 0.0, 0.0])     # gripper pointing down, fingers closing along world y
OPEN, CLOSED = 255, 0                     # actuator8 commands


def set_gripper_stiffness(spec, kp):
    """Rescale Menagerie's gripper servo (default kp = 100 N/m) to a new stiffness kp."""
    act = spec.actuator("actuator8")
    act.gainprm[0] = 0.04 * kp / 255      # so that ctrl 255 still means 'target 0.04 m'
    act.biasprm[1] = -kp                  # spring
    act.biasprm[2] = -0.1 * kp            # damper (same ratio as Menagerie: kv = kp / 10)


def make_scene(size=(0.02, 0.02, 0.02), pos=(0.5, 0.0), mass=0.1, friction=1.0, torsion=0.005,
               condim=3, priority=0, gripper_kp=None, elliptic=False, extra=None):
    """Return (model, data) with the Panda at 'home' and a box called 'object' on the floor."""
    spec = panda_spec()
    if gripper_kp is not None:
        set_gripper_stiffness(spec, gripper_kp)
    if elliptic:                          # better friction model, as the Robotiq 2F-85 model uses
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = 10
    body = spec.worldbody.add_body(name="object", pos=[pos[0], pos[1], size[2]])
    body.add_freejoint(name="object_joint")
    body.add_geom(name="object_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(size),
                  mass=mass, friction=[friction, torsion, 0.0001], condim=condim,
                  priority=priority, rgba=[0.9, 0.2, 0.2, 1])
    if extra is not None:                 # hook to add more things (used in lesson 10.7)
        extra(spec)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    return model, data


def move_ee(model, data, pos, grip, duration=1.5, settle=0.5, quat=DOWN, on_step=None):
    """Move the 'ee' site to pos (IK), along a min-jerk joint path, while commanding the gripper."""
    q_goal, _ = solve_ik(model, data, "ee", np.asarray(pos, float), quat,
                         q_posture=model.key("home").qpos[:7])
    q_start, t0 = data.qpos[:7].copy(), data.time
    while data.time - t0 < duration + settle:
        s = min((data.time - t0) / duration, 1.0)
        data.ctrl[:7] = q_start + (q_goal - q_start) * (10 * s**3 - 15 * s**4 + 6 * s**5)
        data.ctrl[7] = grip
        mujoco.mj_step(model, data)
        if on_step is not None:
            on_step(model, data)          # e.g. record a video frame or log values


def finger_forces(model, data, geom_name="object_geom"):
    """Sum of contact normal forces between the object and each finger body (N)."""
    obj = model.geom(geom_name).id
    forces = {"left_finger": 0.0, "right_finger": 0.0}
    f6 = np.zeros(6)
    for i in range(data.ncon):
        g1, g2 = data.contact[i].geom
        if obj not in (g1, g2):
            continue
        other_body = model.body(model.geom_bodyid[g2 if g1 == obj else g1]).name
        if other_body in forces:
            mujoco.mj_contactForce(model, data, i, f6)
            forces[other_body] += f6[0]   # f6[0] is the normal force
    return forces


def is_grasped(model, data, geom_name="object_geom", min_force=0.1):
    """A simple grasp check: both fingers press on the object."""
    f = finger_forces(model, data, geom_name)
    return f["left_finger"] > min_force and f["right_finger"] > min_force
