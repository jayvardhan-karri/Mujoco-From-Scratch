"""A staircase generator, and a ball bouncing down the stairs."""
import mujoco
from snapshot import snapshot, IMG_DIR


def add_stairs(body, n_steps, depth, rise, width, x0=0.0, name="step"):
    """Add n_steps solid boxes to `body`, climbing along +x from x0. Returns the top height."""
    for k in range(n_steps):
        top = (k + 1) * rise                         # height of this step's surface
        body.add_geom(name=f"{name}{k}", type=mujoco.mjtGeom.mjGEOM_BOX,
                      pos=[x0 + (k + 0.5) * depth, 0, top / 2],
                      size=[depth / 2, width / 2, top / 2],
                      rgba=[0.75 - 0.04 * k, 0.75 - 0.04 * k, 0.8, 1])
    return n_steps * rise


spec = mujoco.MjSpec()
spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[4, 2, 0.1], rgba=[0.5, 0.55, 0.6, 1])
spec.worldbody.add_light(pos=[1, -2, 4], dir=[0, 0.5, -1])
top = add_stairs(spec.worldbody, n_steps=8, depth=0.3, rise=0.15, width=1.2, x0=-1.2)
print(f"top of the stairs: {top:.2f} m")

ball = spec.worldbody.add_body(name="ball", pos=[1.0, 0, top + 0.2])   # above the top step
ball.add_freejoint(name="ball_free")
ball.add_geom(size=[0.1, 0, 0], rgba=[0.9, 0.3, 0.1, 1])

model = spec.compile()
data = mujoco.MjData(model)
data.joint("ball_free").qvel[0] = -1.0          # roll towards the bottom (-x)
for t_print in [0.5, 1.0, 1.5, 2.0, 3.0]:
    while data.time < t_print:
        mujoco.mj_step(model, data)
    x, _, z = data.joint("ball_free").qpos[:3]
    print(f"t={data.time:.1f} s  x={x:+.2f}  z={z:.2f}")
mujoco.mj_resetData(model, data)
mujoco.mj_forward(model, data)
snapshot(model, data, IMG_DIR / "ch07" / "proc_stairs.png", lookat=[0, 0, 0.5], distance=4.5,
         azimuth=40, elevation=-20)
