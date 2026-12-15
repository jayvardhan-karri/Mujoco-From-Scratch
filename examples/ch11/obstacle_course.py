"""Project: take off, fly through four gates around pillars, land - without touching anything.

Run:  .venv\\Scripts\\python.exe examples\\ch11\\obstacle_course.py
Writes a chase-camera video and a top-down plot to site/img/ch11/.
"""
import matplotlib.pyplot as plt
import mediapy
import mujoco
import numpy as np
from scipy.interpolate import CubicSpline

import plotstyle
import quadlib as ql

# ------------------------------------------------------------------ 1. the course
GATES = [  # centre (x, y, z), heading of the gate's normal in degrees
    ((3.0, 0.0, 1.2), 0), ((7.0, 2.0, 1.6), 60), ((5.5, 5.5, 1.3), 180), ((1.5, 4.0, 1.0), 225)]
PILLARS = [(5.2, -0.9), (4.5, 1.3), (6.5, 4.0), (3.6, 6.3), (3.0, 2.6)]   # (x, y)
FINISH = np.array([0.0, 2.0])
GATE_W, GATE_H, POST = 1.2, 1.0, 0.05      # opening width/height, post half-thickness


def build_course():
    spec = mujoco.MjSpec.from_file(str(ql.HERE / "quadrotor.xml"))
    world = spec.worldbody
    for i, (centre, heading) in enumerate(GATES):
        gate = world.add_body(name=f"gate{i}", pos=centre,
                              quat=ql.quat_from_euler(0, 0, np.radians(heading)))
        h = centre[2] + GATE_H / 2                       # posts reach from floor to top bar
        for side in (-1, 1):
            gate.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[POST, POST, h / 2],
                          pos=[0, side * (GATE_W / 2 + POST), h / 2 - centre[2]],
                          rgba=[0.95, 0.45, 0.1, 1])
        gate.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[POST, GATE_W / 2 + 2 * POST, POST],
                      pos=[0, 0, GATE_H / 2 + POST], rgba=[0.95, 0.45, 0.1, 1])
    for x, y in PILLARS:
        world.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[x, y, 1.5], size=[0.25, 1.5, 0],
                       rgba=[0.3, 0.35, 0.8, 1])
    world.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[*FINISH, 0.001], size=[0.3, 0.001, 0],
                   rgba=[0.2, 0.8, 0.3, 1], contype=0, conaffinity=0)   # finish pad (visual only)
    model = spec.compile()
    return model, mujoco.MjData(model)       # default qpos: resting on the start pad


# ------------------------------------------------------------------ 2. the path
def plan_path(start, cruise_speed=2.5):
    """Smooth curve through an approach point, the centre and an exit point of each gate."""
    points = [start]
    for centre, heading in GATES:
        n = np.array([np.cos(np.radians(heading)), np.sin(np.radians(heading)), 0.0])
        points += [np.array(centre) - 0.8 * n, np.array(centre), np.array(centre) + 0.8 * n]
    points.append(np.array([*FINISH, 1.0]))
    points = np.array(points)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    curve = CubicSpline(s, points, bc_type="clamped")       # zero slope at both ends
    duration = 1.875 * s[-1] / cruise_speed                 # min-jerk timing: peak = cruise
    return curve, s[-1], duration, points


def path_reference(curve, length, duration, t):
    """Move along the curve with a min-jerk speed profile: smooth start and stop."""
    s, ds, dds = ql.min_jerk([0.0], [length], duration, t)
    pos = curve(s[0])
    vel = curve(s[0], 1) * ds[0]
    acc = curve(s[0], 2) * ds[0] ** 2 + curve(s[0], 1) * dds[0]
    return pos, vel, acc


# ------------------------------------------------------------------ 3. referee
def gate_frame(i):
    centre, heading = GATES[i]
    c, s = np.cos(np.radians(heading)), np.sin(np.radians(heading))
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])        # gate frame -> world
    return np.array(centre), R


def drone_contacts(model, data, quad_id):
    """Names of everything the drone is touching right now."""
    touching = []
    for c in data.contact[:data.ncon]:
        b1, b2 = model.geom_bodyid[c.geom[0]], model.geom_bodyid[c.geom[1]]
        if quad_id in (b1, b2):
            other = c.geom[1] if b1 == quad_id else c.geom[0]
            touching.append(model.geom(other).name or f"geom {other}")
    return touching


# ------------------------------------------------------------------ 4. fly!
def fly(record=True):
    model, data = build_course()
    quad_id = model.body("quad").id
    ctrl = ql.FlightController(model, dt=0.004)
    takeoff_pos, cruise_start = np.array([0.0, 0.0, 0.075]), np.array([0.0, 0.0, 1.2])
    curve, length, duration, points = plan_path(cruise_start)
    T_TAKEOFF, T_LAND = 2.0, 3.0
    t_end = T_TAKEOFF + duration + T_LAND

    renderer = mujoco.Renderer(model, height=360, width=640) if record else None
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation = 2.2, -22
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False   # hide the yellow ray
    frames, log, passed, failure, cam_yaw = [], [], [], None, 0.0
    prev_side = [None] * len(GATES)
    yaw_ref, disarmed = 0.0, False

    while data.time < t_end + 1.0:
        t = data.time
        s = ql.read_state(data)
        if t < T_TAKEOFF:                                   # phase 1: straight up
            ref = ql.min_jerk(takeoff_pos, cruise_start, T_TAKEOFF, t)
        elif t < T_TAKEOFF + duration:                      # phase 2: the course
            ref = path_reference(curve, length, duration, t - T_TAKEOFF)
        else:                                               # phase 3: land on the pad
            above = np.array([*FINISH, 1.0])
            ref = ql.min_jerk(above, [*FINISH, 0.06], T_LAND, t - T_TAKEOFF - duration)
        if np.linalg.norm(ref[1][:2]) > 0.5:                # nose along the direction of travel
            yaw_ref = np.arctan2(ref[1][1], ref[1][0])
        landing = t > T_TAKEOFF + duration
        if landing and s["pos"][2] < 0.085:                 # touched down: motors off
            disarmed = True
        data.ctrl[:] = 0.0 if disarmed else ctrl.update(s, *ref, yaw_ref=yaw_ref)
        mujoco.mj_step(model, data, 2)

        # referee: the floor may only be touched at the very start and after the landing
        touching = drone_contacts(model, data, quad_id)
        allowed = {"floor"} if (t < 0.3 or landing) else set()
        if failure is None and any(name not in allowed for name in touching):
            failure = (round(t, 2), touching)
        for i in range(len(GATES)):                         # did we fly through gate i?
            centre, R = gate_frame(i)
            local = R.T @ (s["pos"] - centre)
            side = bool(local[0] > 0)                       # in front of the gate?
            if prev_side[i] is False and side and abs(local[1]) < GATE_W / 2 \
                    and abs(local[2]) < GATE_H / 2 and i == len(passed):
                passed.append((i, round(t, 2)))
            prev_side[i] = side
        log.append([t, *s["pos"], *ref[0]])

        if record and len(frames) < t * 25:                 # 25 fps chase camera
            cam_yaw += 0.08 * ((ql.yaw_from_quat(s["quat"]) - cam_yaw + np.pi) % (2 * np.pi) - np.pi)
            cam.lookat[:] = s["pos"]
            cam.azimuth = np.degrees(cam_yaw)
            renderer.update_scene(data, camera=cam, scene_option=opt)
            frames.append(renderer.render())
    return np.array(log), passed, failure, frames, points, t_end


if __name__ == "__main__":
    log, passed, failure, frames, points, t_end = fly()
    for i, t in passed:
        print(f"gate {i + 1} passed at t = {t:5.2f} s")
    landed = np.linalg.norm(log[-1, 1:3] - FINISH) < 0.3 and log[-1, 3] < 0.1
    track_err = np.linalg.norm(log[:, 1:4] - log[:, 4:7], axis=1)
    print(f"max tracking error {track_err.max()*100:.1f} cm")
    if failure is None and len(passed) == len(GATES) and landed:
        print(f"SUCCESS: course completed in {t_end:.2f} s, no collisions, landed on the pad")
    else:
        print(f"FAILED: collision={failure}, gates passed={len(passed)}, landed={landed}")

    mediapy.write_video(plotstyle.IMG / "obstacle_course.mp4", frames, fps=25, crf=30)
    mediapy.write_image(plotstyle.IMG / "obstacle_course_poster.png", frames[len(frames) // 4])

    plotstyle.use()
    fig, ax = plt.subplots(figsize=(7, 6))
    for x, y in PILLARS:
        ax.add_patch(plt.Circle((x, y), 0.25, color="#4d59cc"))
    for i in range(len(GATES)):
        centre, R = gate_frame(i)
        ends = np.array([centre + R @ [0, side * GATE_W / 2, 0] for side in (-1, 1)])
        ax.plot(ends[:, 0], ends[:, 1], color="#f2731a", lw=5, solid_capstyle="butt")
        ax.annotate(f"gate {i + 1}", centre[:2] + [0.25, 0.25])
    ax.plot(log[:, 4], log[:, 5], "--", color=plotstyle.REF, lw=1.2, label="planned path")
    ax.plot(log[:, 1], log[:, 2], label="flown path")
    ax.plot(*points[:, :2].T, ".", color="k", ms=5, label="path points")
    ax.add_patch(plt.Circle(FINISH, 0.3, color="#33cc4d", alpha=0.5))
    ax.add_patch(plt.Circle((0, 0), 0.3, color="#d98c1a", alpha=0.5))
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend(loc="upper left")
    fig.savefig(plotstyle.IMG / "obstacle_course_top.png")
