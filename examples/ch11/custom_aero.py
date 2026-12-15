"""Custom aerodynamics with data.xfrc_applied: ground effect and rotor drag.

Neither effect is part of MuJoCo; we compute them ourselves every step and
push them into the simulation as external forces on the drone body.
"""
import mujoco
import numpy as np

import quadlib as ql

PROP_RADIUS = 0.1      # [m], matches the prop discs in quadrotor.xml
ROTOR_DRAG = 0.04      # [s/m] illustrative value: F_drag = -ROTOR_DRAG * thrust * airspeed


def aero_forces(model, data, ground_effect=True, rotor_drag=True):
    """Return the extra world-frame force on the drone [N]."""
    quad = model.body("quad").id
    R = data.xmat[quad].reshape(3, 3)
    thrust = data.act.sum()                       # current total rotor thrust [N]
    force = np.zeros(3)
    if ground_effect:                             # Cheeseman & Bennett (1955)
        z_rotor = max(data.site("rotor1").xpos[2], PROP_RADIUS / 4 + 1e-3)
        ratio = 1.0 / (1.0 - (PROP_RADIUS / (4.0 * z_rotor)) ** 2)
        force += (ratio - 1.0) * thrust * R[:, 2]     # extra thrust along body z
    if rotor_drag:                                # 'H-force': opposes in-plane airspeed
        v_air = data.qvel[:3] - model.opt.wind    # velocity relative to the air (world)
        v_body = R.T @ v_air
        v_body[2] = 0.0                           # only the part in the rotor plane
        force += R @ (-ROTOR_DRAG * thrust * v_body)
    return force


def hover_thrust_at(height, ground_effect):
    model, data = ql.load_quadrotor()
    data.qpos[2] = height
    ctrl = ql.FlightController(model)
    thrusts = []
    while data.time < 4.0:
        data.xfrc_applied[model.body("quad").id, :3] = aero_forces(model, data, ground_effect, False)
        data.ctrl[:] = ctrl.update(ql.read_state(data), [0, 0, height])
        mujoco.mj_step(model, data, 2)
        if data.time > 3.0:
            thrusts.append(data.ctrl.sum())
    return np.mean(thrusts)


print("height  thrust needed (no ground effect / with ground effect)")
for h in [1.0, 0.4, 0.2, 0.12]:
    print(f"{h:5.2f} m   {hover_thrust_at(h, False):6.3f} N  /  {hover_thrust_at(h, True):6.3f} N")

model, data = ql.load_quadrotor_in_air("ellipsoid")
model.opt.wind[:] = [8.0, 0.0, 0.0]
for drag in [False, True]:
    mujoco.mj_resetDataKeyframe(model, data, model.key("hover").id)
    ctrl = ql.FlightController(model)
    while data.time < 8.0:
        data.xfrc_applied[model.body("quad").id, :3] = aero_forces(model, data, False, drag)
        data.ctrl[:] = ctrl.update(ql.read_state(data), [0, 0, 1])
        mujoco.mj_step(model, data, 2)
    tilt = np.degrees(np.arccos(data.xmat[model.body("quad").id][8]))
    print(f"8 m/s wind, rotor drag {'on ' if drag else 'off'}: lean {tilt:4.1f} deg into the wind")
