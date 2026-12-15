"""Crazyflie 2: actuators are body thrust + 3 body moments, so no mixer is needed."""
from pathlib import Path

import mujoco
import numpy as np

import quadlib as ql

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"
SCENE = MENAGERIE / "bitcraze_crazyflie_2" / "scene.xml"


def fly(moment_range, target=(0.5, 0.0, 0.5), seconds=6.0):
    spec = mujoco.MjSpec.from_file(str(SCENE))
    for name in ["x_moment", "y_moment", "z_moment"]:
        spec.actuator(name).ctrlrange = [-moment_range, moment_range]
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("hover").id)

    mass, J = ql.total_mass(model, "cf2"), ql.body_inertia(model, "cf2")
    dt = model.opt.timestep
    position = ql.PositionController()
    attitude = ql.AttitudeController(J)
    gear = model.actuator_gear[1:4, 3:6].diagonal()     # [-1e-5, -1e-5, -1e-5] Nm per unit ctrl
    max_err_late = 0.0
    while data.time < seconds:
        s = ql.state_from_freejoint(data)
        acc = position.acceleration(s["pos"], s["vel"], target, dt=dt)
        thrust, quat_des = ql.thrust_and_attitude(acc, 0.0, mass, s["quat"])
        torque = attitude.torque(s["quat"], s["omega"], quat_des, dt)
        data.ctrl[0] = thrust                              # newtons, directly
        data.ctrl[1:4] = torque / gear                     # moment = gear * ctrl
        mujoco.mj_step(model, data)                        # (ctrl is clamped to ctrlrange)
        if data.time > seconds - 2.0:
            max_err_late = max(max_err_late, np.linalg.norm(s["pos"] - target))
    tilt = np.degrees(np.arccos(data.xmat[model.body("cf2").id][8]))
    print(f"moment ctrlrange +-{moment_range:<4}: final pos {data.qpos[:3].round(3)}, "
          f"error in last 2 s <= {max_err_late*100:.1f} cm, tilt {tilt:.1f} deg")


fly(moment_range=1)      # as shipped in Menagerie: +-1e-5 Nm
fly(moment_range=100)    # widened by 100x: +-1e-3 Nm
