"""Lesson 12.2: lie down -> stand up -> hold -> get pushed, with a joint PD controller.

Saves a plot (base height, roll + push force, per-foot contact forces) and a short video.
"""
from pathlib import Path

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MENAGERIE = ROOT / "third_party" / "mujoco_menagerie"
OUT = ROOT / "site" / "img" / "ch12"

model = mujoco.MjModel.from_xml_path(str(MENAGERIE / "unitree_go2" / "scene.xml"))
data = mujoco.MjData(model)

KP, KD = 80.0, 4.0
Q_LIE = np.tile([0.0, 1.25, -2.70], 4)               # legs folded under the body
Q_STAND = model.key("home").qpos[7:].copy()          # 0, 0.9, -1.8 per leg
T_LIE, T_RISE = 1.0, 1.5                             # seconds lying, seconds rising
PUSHES = [(4.0, 0.1, 100.0), (6.0, 0.1, 200.0)]      # (start [s], duration [s], force in +y [N])
FEET = ["FL", "FR", "RL", "RR"]
foot_ids = [model.geom(name).id for name in FEET]
base_id = model.body("base").id


def target_angles(t):
    """Joint targets: lie still, then blend smoothly from Q_LIE to Q_STAND."""
    s = np.clip((t - T_LIE) / T_RISE, 0.0, 1.0)
    s = s * s * (3 - 2 * s)                          # smoothstep: zero speed at both ends
    return (1 - s) * Q_LIE + s * Q_STAND


def push_force(t):
    for start, duration, force in PUSHES:
        if start <= t < start + duration:
            return force
    return 0.0


def foot_forces():
    """Normal contact force (N) on each foot geom."""
    forces, f6 = np.zeros(4), np.zeros(6)
    for i in range(data.ncon):
        con = data.contact[i]
        for k, gid in enumerate(foot_ids):
            if gid in (con.geom1, con.geom2):
                mujoco.mj_contactForce(model, data, i, f6)
                forces[k] += f6[0]                   # f6[0] = normal component
    return forces


# Start lying on the floor with the legs folded.
mujoco.mj_resetData(model, data)
data.qpos[2] = 0.12
data.qpos[7:] = Q_LIE

renderer = mujoco.Renderer(model, height=352, width=480)
cam = mujoco.MjvCamera()
cam.distance, cam.azimuth, cam.elevation = 1.4, 160, -15
frames, log = [], {"t": [], "z": [], "push": [], "feet": [], "roll": []}
step = 0
while data.time < 8.0:
    q, qd = data.qpos[7:], data.qvel[6:]
    data.ctrl[:] = KP * (target_angles(data.time) - q) - KD * qd   # PD -> joint torques
    data.xfrc_applied[base_id, :3] = [0.0, push_force(data.time), 0.0]
    mujoco.mj_step(model, data)
    step += 1
    if step % 10 == 0:                               # log at 50 Hz
        w, x, y, z = data.qpos[3:7]
        log["roll"].append(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
        log["t"].append(data.time); log["z"].append(data.qpos[2])
        log["push"].append(push_force(data.time)); log["feet"].append(foot_forces())
    if step % 20 == 0:                               # 500 Hz / 20 = 25 fps video
        cam.lookat[:] = [data.qpos[0], data.qpos[1], 0.15]
        renderer.update_scene(data, camera=cam)
        frames.append(renderer.render())
renderer.close()

t, z, feet = np.array(log["t"]), np.array(log["z"]), np.array(log["feet"])
roll = np.degrees(np.unwrap(log["roll"]))           # unwrap: no jumps at +-180 deg
for when in (0.9, 2.6, 3.9, 4.3, 5.5, 6.3, 7.9):
    k = np.argmin(abs(t - when))
    print(f"t={t[k]:.1f}s  z={z[k]:.3f} m  roll={roll[k]:+7.1f} deg  "
          f"feet [N] = {np.round(feet[k]).astype(int)}  sum={feet[k].sum():.0f}")
print(f"robot weight = {model.body_subtreemass[base_id] * 9.81:.0f} N")

fig, ax = plt.subplots(3, 1, figsize=(7, 6.5), sharex=True)
ax[0].plot(t, z); ax[0].set_ylabel("base height [m]")
ax[1].plot(t, roll, color="tab:purple"); ax[1].set_ylabel("roll [deg]", color="tab:purple")
ax1b = ax[1].twinx()
ax1b.fill_between(t, log["push"], color="tab:red", alpha=0.25)
ax1b.set_ylabel("push [N]", color="tab:red")
for k, name in enumerate(FEET):
    ax[2].plot(t, feet[:, k], label=name, lw=1)
ax[2].set_ylabel("foot normal force [N]"); ax[2].set_xlabel("time [s]")
ax[2].legend(ncol=4, fontsize=8)
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "go2_stand_push.png", dpi=110)
imageio.mimsave(OUT / "go2_stand_push.mp4", frames, fps=25, quality=6)
print(f"saved go2_stand_push.png and go2_stand_push.mp4 ({len(frames)} frames)")
