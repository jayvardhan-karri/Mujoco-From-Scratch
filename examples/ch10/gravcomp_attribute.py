"""Let MuJoCo cancel gravity for you: the body 'gravcomp' and joint 'actuatorgravcomp' attributes."""
import mujoco
import numpy as np

from panda_utils import panda_spec


def hold_home(spec, seconds=2.0):
    """Hold the 'home' pose with Menagerie's position servos; return sag and joint2 forces."""
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    z0 = data.site("ee").xpos[2]
    while data.time < seconds:
        mujoco.mj_step(model, data)
    j2 = model.joint("joint2").dofadr[0]
    return ((z0 - data.site("ee").xpos[2]) * 1000, data.qfrc_gravcomp[j2],
            data.qfrc_passive[j2], data.qfrc_actuator[j2])


spec = panda_spec()
print("plain Menagerie Panda : sag %.2f mm | joint2 gravcomp %.2f passive %.2f actuator %.2f"
      % hold_home(spec))

for body in spec.bodies:                      # every body: upward force = 1 x its weight
    if body.name != "world":
        body.gravcomp = 1.0
print("gravcomp=1 on bodies  : sag %.2f mm | joint2 gravcomp %.2f passive %.2f actuator %.2f"
      % hold_home(spec))

for joint in spec.joints:                     # route that force through the actuators
    joint.actgravcomp = True                  # XML: <joint actuatorgravcomp="true">
print("+ actuatorgravcomp    : sag %.2f mm | joint2 gravcomp %.2f passive %.2f actuator %.2f"
      % hold_home(spec))
