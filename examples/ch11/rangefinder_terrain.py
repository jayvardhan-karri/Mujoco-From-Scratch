"""Terrain following: hold 1 m above the ground using the downward rangefinder."""
import matplotlib.pyplot as plt
import mujoco
import numpy as np

import plotstyle
import quadlib as ql

# --- the world: our quadrotor plus a few blocks and a ramp on the floor (MjSpec, ch. 7)
spec = mujoco.MjSpec.from_file(str(ql.HERE / "quadrotor.xml"))
blocks = [  # (x centre, half length, height, pitch angle in degrees)
    (3.0, 1.0, 0.3, 0), (5.5, 0.75, 0.8, 0), (8.5, 1.5, 0.5, -15), (11.0, 0.5, 1.2, 0)]
for i, (x, half, h, angle) in enumerate(blocks):
    spec.worldbody.add_geom(name=f"block{i}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[x, 0, h / 2],
                            size=[half, 1.0, h / 2], rgba=[0.55, 0.45, 0.35, 1],
                            quat=ql.quat_from_euler(0, np.radians(angle), 0))
model = spec.compile()
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("hover").id)
mujoco.mj_forward(model, data)

ctrl = ql.FlightController(model, dt=0.004)
quad_id = model.body("quad").id
H_REF = 1.0                         # desired height above whatever is below us
OFFSET = 0.05                       # the range site sits 5 cm below the body origin
z_cmd, log, first_touch = 1.0, [], None
while data.time < 14.0:
    s = ql.read_state(data)
    rng = data.sensor("range").data[0]          # distance along the site's +z (pointing down)
    R = data.xmat[quad_id].reshape(3, 3)
    if rng >= 0:                                 # -1 means: the ray hit nothing
        height = rng * R[2, 2] + OFFSET          # tilted ray is longer: use the vertical part
        z_cmd = s["pos"][2] + (H_REF - height)   # climb/descend by the height error
    x_ref = min(1.0 * data.time, 12.5)           # fly along +x at 1 m/s
    data.ctrl[:] = ctrl.update(s, [x_ref, 0.0, z_cmd])
    mujoco.mj_step(model, data, 2)
    if data.ncon > 0 and first_touch is None:     # did we hit anything?
        c = data.contact[0]
        first_touch = (f"t={data.time:.2f} s, x={s['pos'][0]:.2f} m: "
                       f"{model.geom(c.geom[0]).name} touches {model.geom(c.geom[1]).name}")
    log.append([data.time, s["pos"][0], s["pos"][2], rng])

log = np.array(log)
# ground profile under the flight path, measured with mj_ray straight down
xs = np.linspace(-0.5, 13, 400)
ground = []
for x in xs:
    geomid = np.zeros(1, dtype=np.int32)
    dist = mujoco.mj_ray(model, data, np.array([x, 0, 5.0]), np.array([0, 0, -1.0]),
                         None, 1, quad_id, geomid)
    ground.append(5.0 - dist)
ground = np.array(ground)
clearance = log[:, 2] - np.interp(log[:, 1], xs, ground)
print("first contact:", first_touch)
print(f"height of body above ground: min {clearance.min():.2f} m, max {clearance.max():.2f} m")

plotstyle.use()
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.fill_between(xs, 0, ground, color="#c8b59a", label="terrain")
ax.plot(log[:, 1], log[:, 2], label="drone height z")
ax.plot(log[:, 1], log[:, 2] - OFFSET - log[:, 3], ":", lw=1.4, label="ground seen by the rangefinder")
ax.set_xlabel("x [m]")
ax.set_ylabel("z [m]")
ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.savefig(plotstyle.IMG / "rangefinder_terrain.png")
