"""Lesson 12.3: an open-loop trot (sinusoidal joint targets + PD) and how fragile it is."""
from pathlib import Path

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MENAGERIE = ROOT / "third_party" / "mujoco_menagerie"
OUT = ROOT / "site" / "img" / "ch12"
KP, KD = 80.0, 4.0
LEG_PHASE = np.array([0.0, np.pi, np.pi, 0.0])        # FL, FR, RL, RR: diagonal pairs together


def load(step_height=0.0, foot_friction=0.8, payload=0.0):
    """Go2 scene, optionally with a step at x = 1 m, different foot friction or extra mass."""
    spec = mujoco.MjSpec.from_file(str(MENAGERIE / "unitree_go2" / "scene.xml"))
    if step_height > 0:
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[1.5, 0, step_height / 2],
                                size=[0.5, 2.0, step_height / 2], rgba=[0.8, 0.5, 0.3, 1])
    model = spec.compile()
    for foot in ("FL", "FR", "RL", "RR"):
        model.geom(foot).friction[0] = foot_friction
    model.body("base").mass[0] += payload
    return model


def trot_targets(q_stand, t, freq=2.0, thigh_amp=0.3, knee_lift=0.5):
    """Joint targets for a trot: thighs swing, knees fold during the forward swing."""
    q = q_stand.copy()
    for leg in range(4):
        phase = 2 * np.pi * freq * t + LEG_PHASE[leg]
        q[3 * leg + 1] += -thigh_amp * np.sin(phase)                    # thigh swing
        q[3 * leg + 2] += -knee_lift * max(0.0, np.cos(phase))         # bend knee = lift foot
    return q


def run(seconds=6.0, push=0.0, model_args={}, video=None, **gait):
    model = load(**model_args)
    data = mujoco.MjData(model)
    q_stand = model.key("home").qpos[7:].copy()
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    renderer = mujoco.Renderer(model, 352, 480) if video else None
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 1.6, 120, -15
    frames, path, step = [], [], 0
    while data.time < seconds:
        t = data.time
        q_target = q_stand if t < 1.0 else trot_targets(q_stand, t - 1.0, **gait)  # stand 1 s
        data.ctrl[:] = KP * (q_target - data.qpos[7:]) - KD * data.qvel[6:]
        data.xfrc_applied[1, 1] = push if 3.0 <= t < 3.1 else 0.0      # sideways shove at t=3 s
        mujoco.mj_step(model, data)
        step += 1
        if step % 20 == 0:
            path.append(data.qpos[:2].copy())
            if renderer:
                cam.lookat[:] = [data.qpos[0], data.qpos[1], 0.2]
                renderer.update_scene(data, camera=cam)
                frames.append(renderer.render())
    if renderer:
        imageio.mimsave(video, frames, fps=25, quality=6)
    w, x, y, z = data.qpos[3:7]
    yaw = np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    upright = 1 - 2 * (x * x + y * y) > 0.5             # body z-axis still points up?
    return np.array(path), yaw, upright


variants = [
    ("baseline (2 Hz, thigh 0.30)", {}),
    ("frequency 1.5 Hz", {"freq": 1.5}),
    ("thigh amplitude 0.45", {"thigh_amp": 0.45}),
    ("150 N side push", {"push": 150.0}),
    ("200 N side push", {"push": 200.0}),
    ("2 cm step at x=1 m", {"model_args": {"step_height": 0.02}}),
    ("4 cm step at x=1 m", {"model_args": {"step_height": 0.04}}),
    ("icy floor (friction 0.2)", {"model_args": {"foot_friction": 0.2}}),
    ("5 kg payload", {"model_args": {"payload": 5.0}}),
    ("baseline, 20 s", {"seconds": 20.0}),
]
print(f"{'variant':28s} {'x [m]':>6s} {'y [m]':>6s} {'yaw':>6s}  upright")
paths = {}
for name, kwargs in variants:
    path, yaw, upright = run(**kwargs)
    paths[name] = path
    print(f"{name:28s} {path[-1, 0]:6.2f} {path[-1, 1]:6.2f} {yaw:5.0f}d  {upright}")

fig, ax = plt.subplots(figsize=(7, 4))
for name in ("baseline, 20 s", "thigh amplitude 0.45", "200 N side push", "4 cm step at x=1 m"):
    ax.plot(paths[name][:, 0], paths[name][:, 1], label=name)
ax.axvspan(1.0, 2.0, color="tab:brown", alpha=0.15, label="step (only in the step run)")
ax.set_xlabel("x [m] (forward)"); ax.set_ylabel("y [m] (sideways)")
ax.set_ylim(-0.2, 1.0)
ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "go2_trot_paths.png", dpi=110)
run(video=OUT / "go2_trot.mp4")
print("saved go2_trot_paths.png and go2_trot.mp4")
