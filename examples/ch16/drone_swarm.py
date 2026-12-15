# check_site: skip   (GPU project, about a minute plus rendering; run it with tools/run_heavy.py)
"""Lesson 16.8: 4,096 randomized drones on MuJoCo Warp - a domain-randomization robustness test.

Every world holds a different drone (mass, inertia, motor strength, motor lag) in a different
steady wind. Each must fly from hover at (0, 0, 1) to its own target 1-3 m away, using the
chapter-11 cascaded controller (vectorized in swarm_controller.py) tuned for the NOMINAL drone.
    .venv\\Scripts\\python.exe tools\\run_heavy.py examples\\ch16\\drone_swarm.py [--nworld 4096]
Writes runs/swarm_results.npz; swarm_report.py makes the plots and the video from it.
"""
import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import warp as wp

import gpu_utils as gu
from swarm_controller import BatchFlightController

sys.path.insert(0, str(gu.ROOT / "examples" / "ch11"))
import quadlib as ql  # noqa: E402

mjw = gu.mjw
parser = argparse.ArgumentParser()
parser.add_argument("--nworld", type=int, default=4096)
parser.add_argument("--seconds", type=float, default=8.0)
args = parser.parse_args()
N, DT, TOL = args.nworld, 0.004, 0.10            # control period [s], "arrived" tolerance [m]
rng = np.random.default_rng(16)

# ---------------------------------------------------------------- 1. the batch, with air
mjm = mujoco.MjModel.from_xml_path(str(gu.QUAD_XML))
mjm.opt.density = 1.225                          # air ON before put_model, or wind does nothing
quad = mjm.body("quad").id
m, d = gu.make_batch(mjm, N, nconmax=8, njmax=32, keyframe=0,
                     batch_fields=("body_mass", "body_inertia", "body_subtreemass",
                                   "actuator_gainprm", "actuator_dynprm"))

# ---------------------------------------------------------------- 2. one random drone per world
p = {"mass": rng.uniform(0.8, 1.4, N),                        # payload / battery: -20 % ... +40 %
     "inertia": rng.uniform(0.85, 1.15, (N, 3)),              # extra per-axis spread
     "motor": rng.uniform(0.85, 1.10, (N, 4)),                # each motor's strength
     "tau": rng.uniform(0.015, 0.040, N),                     # motor time constant [s] (nominal 0.02)
     "wind_speed": rng.uniform(0.0, 10.0, N),                 # steady wind [m/s]
     "wind_dir": rng.uniform(-np.pi, np.pi, N)}
mass, inertia = m.body_mass.numpy(), m.body_inertia.numpy()
gain, dynprm = m.actuator_gainprm.numpy(), m.actuator_dynprm.numpy()
mass[:, quad] *= p["mass"]
inertia[:, quad] *= p["mass"][:, None] * p["inertia"]
gain[:, :, 0] *= p["motor"]
dynprm[:, :, 0] = p["tau"][:, None]
for field, value in ((m.body_mass, mass), (m.body_inertia, inertia),
                     (m.actuator_gainprm, gain), (m.actuator_dynprm, dynprm)):
    field.assign(value)
wind = np.stack([np.cos(p["wind_dir"]), np.sin(p["wind_dir"]), np.zeros(N)], 1) * p["wind_speed"][:, None]
m.opt.wind = wp.array(wind, dtype=wp.vec3)        # an Option array: replace it (before capturing!)
mjw.set_const(m, d)

# ---------------------------------------------------------------- 3. missions
heading = rng.uniform(-np.pi, np.pi, N)
dist = rng.uniform(1.0, 3.0, N)
target = np.stack([dist * np.cos(heading), dist * np.sin(heading), 1.0 + rng.uniform(-0.5, 1.0, N)], 1)

# ---------------------------------------------------------------- 4. fly
ctl = BatchFlightController(N, ql.total_mass(mjm), ql.body_inertia(mjm), ql.allocation_matrix(mjm),
                            *mjm.actuator_ctrlrange[0], dt=DT)
physics = gu.capture(m, d, nsub=2)                # 2 x 2 ms = one control period
nctrl = int(args.seconds / DT)
err = np.zeros((nctrl, N), np.float32)            # distance to target, every control step
tilt_max, z_min = np.zeros(N), np.full(N, np.inf)
frames_qpos = []                                  # all worlds' qpos at 25 Hz (video)
t0 = time.perf_counter()
for k in range(nctrl):
    qpos, qvel = d.qpos.numpy(), d.qvel.numpy()   # GPU -> CPU: 13 numbers per drone
    d.ctrl.assign(ctl.update(qpos, qvel, target))  # NumPy controller for all drones at once
    wp.capture_launch(physics)                     # 2 physics steps of all worlds
    err[k] = np.linalg.norm(qpos[:, :3] - target, axis=1)
    tilt_max = np.maximum(tilt_max, 2 * np.arccos(np.clip(np.hypot(qpos[:, 3], qpos[:, 6]), 0, 1)))
    z_min = np.minimum(z_min, qpos[:, 2])
    if k % 10 == 0:
        frames_qpos.append(qpos.astype(np.float32))
wall = time.perf_counter() - t0
print(f"{N} drones x {args.seconds:.0f} s ({nctrl * 2 * N / 1e6:.1f} M physics steps) in {wall:.1f} s "
      f"-> {nctrl * 2 * N / wall / 1e6:.2f} M steps/s, including the NumPy controller")
print("overflow flags seen:", np.unique(d.overflow.numpy()))

# ---------------------------------------------------------------- 5. statistics
t = (np.arange(nctrl) + 1) * DT
inside = err < TOL
outside_after = np.flip(np.logical_or.accumulate(np.flip(~inside, 0), 0), 0)   # leaves later?
settled = ~outside_after                                                       # (time, world)
settle_time = np.where(settled.any(0), t[np.argmax(settled, 0)], np.inf)
crashed = (z_min < 0.1) | (tilt_max > np.radians(90)) | ~np.isfinite(err).all(0)   # hit the ground / flipped
success = ~crashed & (settle_time <= args.seconds - 1.0)      # arrived and stayed for >= 1 s
print(f"success: {success.sum()} / {N} = {success.mean() * 100:.1f} %   crashed: {crashed.sum()}")
st = settle_time[success]
if len(st):
    print(f"settling time (to within {TOL * 100:.0f} cm): median {np.median(st):.2f} s, "
          f"90th percentile {np.percentile(st, 90):.2f} s, max {st.max():.2f} s")
print(f"final error: median {np.median(err[-1]) * 100:.1f} cm, max {err[-1].max() * 100:.1f} cm; "
      f"max tilt: median {np.degrees(np.median(tilt_max)):.0f} deg, max {np.degrees(tilt_max.max()):.0f} deg")
badness = np.where(crashed, 2e9, np.where(success, settle_time, 1e9)) + err[-1]   # crashes first
worst = np.argsort(badness)[::-1][:5]
print("worst worlds:   world  settle[s]  final err[cm]  lowest z[m]  mass x  weakest motor  tau[ms]  wind[m/s]")
for w in worst:
    print(f"               {w:5d}  {settle_time[w]:8.2f}  {err[-1, w] * 100:12.1f}  {z_min[w]:11.2f}  {p['mass'][w]:6.2f}"
          f"  {p['motor'][w].min():13.2f}  {p['tau'][w] * 1000:7.0f}  {p['wind_speed'][w]:9.1f}")

p["thrust_needed"] = p["mass"] / p["motor"].mean(axis=1)    # hover thrust needed / what the controller assumes
for key, edges in (("mass", [0.8, 1.1, 1.2, 1.3, 1.4]), ("thrust_needed", [0.7, 1.1, 1.2, 1.3, 1.4, 1.6]),
                   ("wind_speed", [0, 3, 6, 10])):
    bins = [f"{lo:g}-{hi:g}: {success[(p[key] >= lo) & (p[key] < hi)].mean() * 100:3.0f} %"
            for lo, hi in zip(edges[:-1], edges[1:])]
    print(f"success by {key + ':':14s} " + "  ".join(bins))

# keep the file small: error percentiles over time, and the recorded motion of 16 worlds for the video
video = list(np.random.default_rng(0).choice(np.setdiff1d(np.arange(N), worst[:4]), 12, replace=False))
video += list(worst[:4])                                       # 12 random worlds + the 4 worst
out = Path(__file__).resolve().parent / "runs"
out.mkdir(exist_ok=True)
np.savez_compressed(out / "swarm_results.npz", t=t, err_pct=np.percentile(err, [50, 90, 99, 100], axis=1),
                    final_err=err[-1], settle_time=settle_time, success=success, crashed=crashed,
                    tilt_max=tilt_max, z_min=z_min, target=target, worst=worst, video_worlds=video,
                    frames_qpos=np.array(frames_qpos)[:, video], **p)
print("saved runs/swarm_results.npz")
