"""Exercise solution: a 300 g payload the controller does not know about."""
import mujoco

import quadlib as ql

spec = mujoco.MjSpec.from_file(str(ql.HERE / "quadrotor.xml"))
spec.body("quad").add_geom(name="payload", type=mujoco.mjtGeom.mjGEOM_BOX,
                           size=[0.04, 0.04, 0.03], pos=[0, 0, -0.08], mass=0.3,
                           rgba=[0.9, 0.8, 0.2, 1])
model = spec.compile()          # adding a geom keeps nq the same: the keyframe still fits
data = mujoco.MjData(model)

nominal, _ = ql.load_quadrotor()            # the model WITHOUT payload
for use_integral in [False, True]:
    mujoco.mj_resetDataKeyframe(model, data, model.key("hover").id)
    ctrl = ql.FlightController(nominal, use_integral=use_integral)   # thinks m = 0.914 kg
    z_log = []
    while data.time < 8.0:
        data.ctrl[:] = ctrl.update(ql.read_state(data), [0, 0, 1.0])
        mujoco.mj_step(model, data, 2)
        z_log.append(data.qpos[2])
    print(f"integral {'on ' if use_integral else 'off'}: lowest z {min(z_log):.3f} m, "
          f"z after 8 s {z_log[-1]:.3f} m, thrust per motor {data.ctrl.mean():.2f} N")

mass = ql.total_mass(model)
print(f"true mass {mass:.3f} kg -> hover thrust {mass * ql.G / 4:.2f} N per motor, "
      f"thrust-to-weight {4 * 6.0 / (mass * ql.G):.2f}")
