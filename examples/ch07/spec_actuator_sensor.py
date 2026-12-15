"""Add a position actuator and sensors to a code-built pendulum."""
import mujoco
import numpy as np

spec = mujoco.MjSpec()
arm = spec.worldbody.add_body(name="arm", pos=[0, 0, 1])
arm.add_joint(name="hinge", axis=[0, 1, 0], damping=0.1)
arm.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0, 0, 0, -0.5], size=[0.03, 0, 0])
arm.add_site(name="tip", pos=[0, 0, -0.5])

# Actuator: what it drives (target + trntype), then what kind it is
act = spec.add_actuator(name="servo", target="hinge", trntype=mujoco.mjtTrn.mjTRN_JOINT)
act.set_to_position(kp=50, dampratio=1)      # like <position kp="50" dampratio="1"/>
act.ctrlrange = [-1.57, 1.57]                # radians: ctrl is always SI at run time

# Sensors: type + which object they look at
spec.add_sensor(name="angle", type=mujoco.mjtSensor.mjSENS_JOINTPOS,
                objtype=mujoco.mjtObj.mjOBJ_JOINT, objname="hinge")
spec.add_sensor(name="tip_pos", type=mujoco.mjtSensor.mjSENS_FRAMEPOS,
                objtype=mujoco.mjtObj.mjOBJ_SITE, objname="tip")

model = spec.compile()
data = mujoco.MjData(model)
print("nu =", model.nu, " nsensor =", model.nsensor, " nsensordata =", model.nsensordata)

data.ctrl[0] = np.radians(45)                # ask for 45 degrees
while data.time < 2.0:
    mujoco.mj_step(model, data)

print(f"angle sensor: {np.degrees(data.sensor('angle').data[0]):.1f} deg")
print("tip position:", np.round(data.sensor("tip_pos").data, 3))
