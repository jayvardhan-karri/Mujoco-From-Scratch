"""Project: the Panda picks a cube up at A and places it at B, driven by a state machine.

Run:   .venv\\Scripts\\python.exe examples\\ch10\\pick_and_place.py          (prints + plot)
       .venv\\Scripts\\python.exe examples\\ch10\\pick_and_place.py --video  (also writes an MP4)
       .venv\\Scripts\\python.exe examples\\ch10\\pick_and_place.py --weak   (watch it fail)
"""
import sys
from pathlib import Path

import imageio
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from grasp_lab import CLOSED, DOWN, OPEN, finger_forces, is_grasped, make_scene
from ik import solve_ik

A = np.array([0.45, -0.25])               # where the cube starts (x, y)
B = np.array([0.45, 0.25])                # where it must end up
CUBE_HALF = 0.02                          # 4 cm cube
SAFE_Z, GRASP_Z = 0.15, CUBE_HALF         # travel height and grasp height of the 'ee' site
IMG = Path(__file__).resolve().parents[2] / "site" / "img" / "ch10"


def add_markers(spec):
    """Flat discs on the floor at A and B (visual only: contype = conaffinity = 0)."""
    for name, (x, y), rgba in [("A", A, [1, 0.6, 0, 0.5]), ("B", B, [0, 0.8, 0, 0.5])]:
        spec.worldbody.add_geom(name=f"marker_{name}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                                pos=[x, y, 0.001], size=[0.04, 0.001, 0], rgba=rgba,
                                contype=0, conaffinity=0)


WEAK = "--weak" in sys.argv               # try: Menagerie's default gripper and a 0.3 kg cube
model, data = make_scene(pos=A, mass=0.3 if WEAK else 0.1, gripper_kp=None if WEAK else 1000,
                         extra=add_markers)
HOME = model.key("home").qpos[:7].copy()

# Each state: (target x, y, z for the 'ee' site, gripper command, move duration in s)
STATES = {
    "approach": (*A, SAFE_Z, OPEN, 1.5),
    "descend":  (*A, GRASP_Z, OPEN, 1.0),
    "close":    (*A, GRASP_Z, CLOSED, 0.5),
    "lift":     (*A, SAFE_Z, CLOSED, 1.0),
    "move":     (*B, SAFE_Z, CLOSED, 2.0),
    "lower":    (*B, GRASP_Z + 0.005, CLOSED, 1.0),
    "release":  (*B, GRASP_Z + 0.005, OPEN, 0.5),
    "retreat":  (*B, SAFE_Z, OPEN, 1.0),
}
NEXT = dict(zip(STATES, list(STATES)[1:] + ["done"]))


def enter(state):
    """Plan the joint-space move for a new state: IK once, then min-jerk interpolation."""
    if state == "done":
        return {"name": "done"}
    x, y, z, grip, duration = STATES[state]
    q_goal, err = solve_ik(model, data, "ee", np.array([x, y, z]), DOWN, q_posture=HOME)
    return {"name": state, "t0": data.time, "q0": data.qpos[:7].copy(), "q1": q_goal,
            "grip": grip, "T": duration}


state, attempts = enter("approach"), 0
log ={"t": [], "ee_z": [], "cube_z": [], "width": [], "squeeze": [], "state": []}
frames, want_video = [], "--video" in sys.argv
renderer = mujoco.Renderer(model, height=352, width=480) if want_video else None
cam = mujoco.MjvCamera()
cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [0.35, 0, 0.15], 1.5, 180, -25

while state["name"] != "done" and data.time < 20.0:
    # --- 1. command: follow the planned joint path of the current state
    s = min((data.time - state["t0"]) / state["T"], 1.0)
    data.ctrl[:7] = state["q0"] + (state["q1"] - state["q0"]) * (10 * s**3 - 15 * s**4 + 6 * s**5)
    data.ctrl[7] = state["grip"]
    mujoco.mj_step(model, data)

    # --- 2. transitions: is this state finished? (time is up AND its condition holds)
    elapsed = data.time - state["t0"]
    target = np.array(STATES[state["name"]][:3])
    reached = np.linalg.norm(data.site("ee").xpos - target) < 0.015    # within 1.5 cm
    name = state["name"]
    failed = ((name == "close" and elapsed > 2.0)                       # never got a grasp
              or (name in ("lift", "move") and elapsed > 0.3 and not is_grasped(model, data)))
    if failed:
        attempts += 1
        print(f"t={data.time:5.2f} s  {name}: lost the cube (attempt {attempts})")
        state = enter("approach" if attempts < 3 else "done")          # retry, or give up
    elif name == "close" and elapsed > state["T"] and is_grasped(model, data):
        state = enter(NEXT[name])                                       # both fingers press
    elif name == "release" and elapsed > state["T"]:
        state = enter(NEXT[name])                                       # time-based
    elif name not in ("close", "release") and elapsed > state["T"] and reached:
        state = enter(NEXT[name])                                       # arrived
    if state["name"] != name:
        print(f"t={data.time:5.2f} s  {name:8s} -> {state['name']}")

    # --- 3. logging (and video frames at 30 fps)
    f = finger_forces(model, data)
    log["t"].append(data.time); log["ee_z"].append(data.site("ee").xpos[2])
    log["cube_z"].append(data.body("object").xpos[2]); log["width"].append(data.qpos[7] + data.qpos[8])
    log["squeeze"].append(f["left_finger"] + f["right_finger"]); log["state"].append(name)
    if renderer is not None and len(frames) < data.time * 30:
        renderer.update_scene(data, camera=cam)
        frames.append(renderer.render())

for _ in range(500):                      # let everything settle for 1 s, then judge
    mujoco.mj_step(model, data)
cube = data.body("object").xpos
error_xy = np.linalg.norm(cube[:2] - B)
on_floor = abs(cube[2] - CUBE_HALF) < 0.003
free = not any(finger_forces(model, data).values())
print(f"cube at {cube.round(3)}: {error_xy * 1000:.1f} mm from B, on floor: {on_floor}, "
      f"released: {free}")
print("SUCCESS" if error_xy < 0.01 and on_floor and free else "FAILURE")

# --- plot: heights, gripper width and squeeze force, with the states shaded
t = np.array(log["t"])
fig, ax = plt.subplots(3, 1, figsize=(6.4, 6.0), sharex=True)
ax[0].plot(t, log["ee_z"], label="ee site z"); ax[0].plot(t, log["cube_z"], label="cube z")
ax[0].set_ylabel("height (m)"); ax[0].legend(fontsize=8, loc="center right")
ax[1].plot(t, np.array(log["width"]) * 1000); ax[1].set_ylabel("finger width (mm)")
ax[2].plot(t, log["squeeze"]); ax[2].set_ylabel("finger force (N)"); ax[2].set_xlabel("time (s)")
starts = [0] + [i for i in range(1, len(t)) if log["state"][i] != log["state"][i - 1]]
for i in starts:
    for a in ax:
        a.axvline(t[i], color="gray", lw=0.5)
    ax[0].text(t[i] + 0.05, 0.54, log["state"][i], fontsize=7, rotation=90, va="top")
ax[0].set_ylim(-0.01, 0.56)
fig.tight_layout()
fig.savefig(IMG / ("pick_and_place_weak.png" if WEAK else "pick_and_place_plot.png"), dpi=110)

if want_video and not WEAK:
    imageio.mimsave(IMG / "pick_and_place.mp4", frames, fps=30)
    imageio.imwrite(IMG / "pick_and_place_frame.png", frames[len(frames) * 2 // 5])
    print(f"video: {len(frames)} frames, {(IMG / 'pick_and_place.mp4').stat().st_size // 1024} KB")
