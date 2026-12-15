"""Shared helpers for chapter 10: the Menagerie Panda with an end-effector site.

Import it from any script in this folder:   from panda_utils import load_panda
"""
from pathlib import Path

import mujoco

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"
PANDA_DIR = MENAGERIE / "franka_emika_panda"
ARM_JOINTS = [f"joint{i}" for i in range(1, 8)]     # the 7 arm joints (not the fingers)
TCP_OFFSET = 0.1034   # Franka's tool centre point: 10.34 cm along the hand's z axis


def panda_spec(scene=True):
    """MjSpec of the Panda (scene.xml adds floor + lights) with an 'ee' site added.

    panda.xml has no sites at all, so we add one between the fingertips: the point we
    want to position when grasping ("tool centre point", TCP).
    """
    spec = mujoco.MjSpec.from_file(str(PANDA_DIR / ("scene.xml" if scene else "panda.xml")))
    spec.body("hand").add_site(name="ee", pos=[0, 0, TCP_OFFSET], size=[0.01, 0.01, 0.01],
                               rgba=[1, 0.5, 0, 1], group=1)
    return spec


def panda_torque_spec(scene=True):
    """Like panda_spec(), but the 7 arm actuators become torque motors (ctrl = N m).

    Menagerie's actuator1..7 are position servos. For torque control we turn each one
    into a motor and use its force limit (87 or 12 N m) as the control range.
    The gripper (actuator8) is left as it is.
    """
    spec = panda_spec(scene)
    for i in range(1, 8):
        act = spec.actuator(f"actuator{i}")
        act.set_to_motor()                      # gain 1, no bias: force = ctrl
        act.ctrlrange = act.forcerange.copy()   # e.g. [-87, 87] N m
    home = spec.key("home")                     # its ctrl held 7 target ANGLES + gripper;
    home.ctrl = [0.0] * 7 + [home.ctrl[7]]      # as torques those would be wrong -> zeros
    return spec


def load_panda(scene=True, torque=False):
    """Compile the Panda (+ 'ee' site), make MjData, reset to the 'home' keyframe."""
    model = (panda_torque_spec(scene) if torque else panda_spec(scene)).compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    return model, data
