# check_site: skip   (GPU job, about a minute; run it with tools/run_heavy.py)
"""Lesson 16.x, exercise 2: can a stronger altitude integrator rescue the failing drones of lesson 16.8?

1024 drones that need 40-60 % more hover thrust than the controller assumes: 30-40 % heavier than
nominal, with worn motors (85-92 % strength), each sent to a LOW target (z = 0.5-0.9 m), no wind.
The same worlds are flown three times: with the chapter-11 gains; with the velocity integrator's
z gain doubled and its clamp raised from 1.5 to 4; and with the chapter-11 gains but a perfect
hover-thrust feed-forward (the controller is told each drone's mass / motor strength).
Run:  .venv\\Scripts\\python.exe tools\\run_heavy.py examples\\ch16\\ex_heavy_drones.py
"""
import sys

import mujoco
import numpy as np
import warp as wp

import gpu_utils as gu
from swarm_controller import BatchFlightController

sys.path.insert(0, str(gu.ROOT / "examples" / "ch11"))
import quadlib as ql  # noqa: E402

mjw = gu.mjw
N, DT, SECONDS = 1024, 0.004, 6.0
rng = np.random.default_rng(8)
mass_scale = rng.uniform(1.3, 1.4, N)
motor_scale = rng.uniform(0.85, 0.92, (N, 4))
heading, dist = rng.uniform(-np.pi, np.pi, N), rng.uniform(1.0, 3.0, N)
target = np.stack([dist * np.cos(heading), dist * np.sin(heading), rng.uniform(0.5, 0.9, N)], 1)
mjm = mujoco.MjModel.from_xml_path(str(gu.QUAD_XML))
quad = mjm.body("quad").id


def fly(label, feedforward=False, **gains):
    m, d = gu.make_batch(mjm, N, nconmax=8, njmax=32, keyframe=0,
                         batch_fields=("body_mass", "body_inertia", "body_subtreemass", "actuator_gainprm"))
    mass, inertia, gain = m.body_mass.numpy(), m.body_inertia.numpy(), m.actuator_gainprm.numpy()
    gain[:, :, 0] *= motor_scale
    m.actuator_gainprm.assign(gain)
    mass[:, quad] *= mass_scale
    inertia[:, quad] *= mass_scale[:, None]
    m.body_mass.assign(mass)
    m.body_inertia.assign(inertia)
    mjw.set_const(m, d)
    ctl_mass = ql.total_mass(mjm)                     # what the controller believes
    if feedforward:                                   # per-drone column (N, 1): broadcasts over x, y, z
        ctl_mass = ctl_mass * (mass_scale / motor_scale.mean(axis=1))[:, None]
    ctl = BatchFlightController(N, ctl_mass, ql.body_inertia(mjm), ql.allocation_matrix(mjm),
                                *mjm.actuator_ctrlrange[0], dt=DT, **gains)
    physics = gu.capture(m, d, nsub=2)
    z_min, err = np.full(N, np.inf), None
    for _ in range(int(SECONDS / DT)):
        qpos, qvel = d.qpos.numpy(), d.qvel.numpy()
        d.ctrl.assign(ctl.update(qpos, qvel, target))
        wp.capture_launch(physics)
        z_min = np.minimum(z_min, qpos[:, 2])
        err = np.linalg.norm(qpos[:, :3] - target, axis=1)
    crashed = z_min < 0.1
    ok = ~crashed & (err < 0.10)
    print(f"{label:26s} crashed {crashed.mean() * 100:5.1f} %, "
          f"within 10 cm after {SECONDS:.0f} s: {ok.mean() * 100:5.1f} %, lowest point {z_min.min():.3f} m")


fly("chapter-11 gains")
fly("stronger z integrator", ki_vel=(0.8, 0.8, 4.0), vel_int_limit=4.0)
fly("hover-thrust feed-forward", feedforward=True)
