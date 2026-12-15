"""Smooth trajectories: min-jerk segments with velocity/acceleration feed-forward.

Flies the same waypoints as waypoints.py, records a chase-camera video and
plots both flights for comparison.
"""
import matplotlib.pyplot as plt
import mediapy
import mujoco
import numpy as np

import plotstyle
import quadlib as ql
from waypoints import WAYPOINTS, fly_waypoints

START = np.array([0.0, 0.0, 1.0])            # where the hover keyframe puts us
POINTS = np.vstack([START, WAYPOINTS])
SPEED = 1.5                                  # average speed per segment [m/s]

# each segment: (start time, duration, from, to)
segments, t0 = [], 0.0
for p0, p1 in zip(POINTS[:-1], POINTS[1:]):
    duration = max(1.0, np.linalg.norm(p1 - p0) / SPEED)
    segments.append((t0, duration, p0, p1))
    t0 += duration
T_END = t0


def reference(t):
    """Position, velocity and acceleration we want at time t."""
    for start, duration, p0, p1 in segments:
        if t < start + duration:
            return ql.min_jerk(p0, p1, duration, t - start)
    return ql.min_jerk(POINTS[-2], POINTS[-1], 1.0, 1.0)   # stay at the end


model, data = ql.load_quadrotor()
ctrl = ql.FlightController(model, dt=0.004)
n_sub = round(ctrl.dt / model.opt.timestep)
renderer = mujoco.Renderer(model, height=360, width=640)
opt = mujoco.MjvOption()
opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False
trail = np.array([reference(t)[0] for t in np.arange(0, T_END, 0.05)])

frames, log, yaw_ref = [], [], 0.0
while data.time < T_END + 1.5:
    s = ql.read_state(data)
    p_ref, v_ref, a_ref = reference(data.time)
    if np.linalg.norm(v_ref[:2]) > 0.3:                 # face where we are going
        yaw_ref = np.arctan2(v_ref[1], v_ref[0])
    data.ctrl[:] = ctrl.update(s, p_ref, v_ref, a_ref, yaw_ref)
    mujoco.mj_step(model, data, n_sub)
    log.append([data.time, *s["pos"], *p_ref])
    if len(frames) < data.time * 30:                    # 30 frames per second
        renderer.update_scene(data, camera="chase", scene_option=opt)
        for p in trail:                                 # draw the planned path
            g = renderer.scene.geoms[renderer.scene.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, [0.015, 0, 0], p,
                                np.eye(3).flatten(), [1, 0.85, 0.2, 0.8])
            renderer.scene.ngeom += 1
        frames.append(renderer.render())

log = np.array(log)
track_err = np.linalg.norm(log[:, 1:4] - log[:, 4:7], axis=1)
print(f"trajectory time {T_END:.2f} s, max tracking error {track_err.max()*100:.1f} cm, "
      f"mean {track_err.mean()*100:.1f} cm")
mediapy.write_video(plotstyle.IMG / "min_jerk_flight.mp4", frames, fps=30)
mediapy.write_image(plotstyle.IMG / "min_jerk_flight_poster.png", frames[len(frames) // 3])

wp_log, _ = fly_waypoints()
plotstyle.use()
fig = plt.figure(figsize=(10, 4.2))
ax3d = fig.add_subplot(1, 2, 1, projection="3d")
ax3d.plot(*log[:, 1:4].T, label="min-jerk flight")
ax3d.plot(*wp_log[:, 1:4].T, label="waypoint jumps")
ax3d.scatter(*POINTS.T, color="k", s=15)
ax3d.set_xlabel("x [m]"); ax3d.set_ylabel("y [m]"); ax3d.set_zlabel("z [m]")
ax3d.legend(loc="upper left")
ax2 = fig.add_subplot(1, 2, 2)
ax2.plot(log[:, 1], log[:, 2], label="min-jerk flight")
ax2.plot(wp_log[:, 1], wp_log[:, 2], label="waypoint jumps")
ax2.scatter(POINTS[:, 0], POINTS[:, 1], color="k", s=15, zorder=3, label="waypoints")
ax2.set_aspect("equal"); ax2.set_xlabel("x [m]"); ax2.set_ylabel("y [m]")
ax2.set_title("top view")
ax2.legend(loc="center")
fig.savefig(plotstyle.IMG / "min_jerk_vs_waypoints.png")
