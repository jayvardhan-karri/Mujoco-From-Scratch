"""Exercise solution: a 100 g ball hanging from the drone on a 0.6 m rope (a limited tendon)."""
import mujoco
import numpy as np

import quadlib as ql

spec = mujoco.MjSpec.from_file(str(ql.HERE / "quadrotor.xml"))
spec.body("quad").add_site(name="hook", pos=[0, 0, -0.04])
ball = spec.worldbody.add_body(name="payload", pos=[0, 0, 0.4])      # 0.6 m below the hook at z = 1
ball.add_freejoint()
ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.04], mass=0.1, rgba=[0.9, 0.2, 0.2, 1])
ball.add_site(name="eye")
rope = spec.add_tendon(name="rope", limited=True, range=[0, 0.6])   # length may not exceed 0.6 m
rope.wrap_site("hook")
rope.wrap_site("eye")
spec.delete(spec.key("hover"))     # the old keyframe has the wrong number of qpos
model = spec.compile()
data = mujoco.MjData(model)
data.qpos[2] = 1.0                  # drone at 1 m (its free joint comes first in qpos)
data.ctrl[:] = data.act[:] = ql.hover_thrust(model)
mujoco.mj_forward(model, data)

ctrl = ql.FlightController(model)   # total_mass('quad') does not include the ball!
max_swing, touched = 0.0, False
while data.time < 10.0:
    s = ql.read_state(data)
    target = [2.0, 0.0, 1.5] if data.time > 1.0 else [0.0, 0.0, 1.0]
    data.ctrl[:] = ctrl.update(s, target)
    mujoco.mj_step(model, data, 2)
    hook, eye = data.site("hook").xpos, data.site("eye").xpos
    swing = np.degrees(np.arccos(np.clip((hook[2] - eye[2]) / np.linalg.norm(hook - eye), -1, 1)))
    max_swing = max(max_swing, swing)
    touched = touched or data.ncon > 0
print(f"drone at {data.qpos[:3].round(3)}, payload at {data.body('payload').xpos.round(3)}")
print(f"rope length now {data.ten_length[0]:.3f} m, max swing angle {max_swing:.1f} deg, "
      f"touched anything: {touched}")
