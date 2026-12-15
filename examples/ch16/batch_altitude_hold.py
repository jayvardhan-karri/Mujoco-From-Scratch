"""Lesson 16.5: new controls for every world at every control step - three ways.

4096 quadrotors, each holding its own target height with a PD controller.
  A) NumPy controller: copy z, vz to the CPU, compute thrusts, copy them back.
  B) Warp-kernel controller: the same formula runs on the GPU, launched from Python.
  C) Like B, but the controller plus two physics steps are recorded as one CUDA graph.
Run:  .venv\\Scripts\\python.exe tools\\run_heavy.py examples\\ch16\\batch_altitude_hold.py
"""
import time

import mujoco
import numpy as np
import warp as wp

import gpu_utils as gu
mjw = gu.mjw

NWORLD, KP, KD, HOVER = 4096, 1.0, 0.8, 2.241585      # gains in N per motor per m, per m/s
mjm = mujoco.MjModel.from_xml_path(str(gu.QUAD_XML))
z_ref = np.random.default_rng(0).uniform(0.5, 2.0, NWORLD)   # one target height per world


@wp.kernel
def altitude_pd(qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float),
                z_ref: wp.array(dtype=float), ctrl: wp.array2d(dtype=float)):
    w = wp.tid()                                      # this thread handles world w
    u = HOVER + KP * (z_ref[w] - qpos[w, 2]) - KD * qvel[w, 2]
    u = wp.clamp(u, 0.0, 6.0)
    for i in range(4):
        ctrl[w, i] = u


def run(version, seconds=2.0):
    m, d = gu.make_batch(mjm, NWORLD, keyframe=0)     # all worlds hover at z = 1 m
    nctrl = int(seconds / 0.004)                      # controller at 250 Hz = every 2 steps
    z_ref_gpu = wp.array(z_ref, dtype=float)          # CPU -> GPU, once
    if version == "C":
        with wp.ScopedCapture() as cap:               # record: controller, step, step
            wp.launch(altitude_pd, dim=NWORLD, inputs=[d.qpos, d.qvel, z_ref_gpu], outputs=[d.ctrl])
            mjw.step(m, d)
            mjw.step(m, d)
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(nctrl):
        if version == "A":
            z, vz = d.qpos.numpy()[:, 2], d.qvel.numpy()[:, 2]          # GPU -> CPU
            u = np.clip(HOVER + KP * (z_ref - z) - KD * vz, 0.0, 6.0)
            d.ctrl.assign(np.repeat(u[:, None], 4, axis=1))           # CPU -> GPU
            mjw.step(m, d)
            mjw.step(m, d)
        elif version == "B":
            wp.launch(altitude_pd, dim=NWORLD, inputs=[d.qpos, d.qvel, z_ref_gpu], outputs=[d.ctrl])
            mjw.step(m, d)
            mjw.step(m, d)
        else:
            wp.capture_launch(cap.graph)                                # replay all three
    wp.synchronize()
    wall = time.perf_counter() - t0
    err = np.abs(d.qpos.numpy()[:, 2] - z_ref)
    print(f"{version}: {nctrl * 2} steps x {NWORLD} worlds in {wall:5.2f} s "
          f"= {nctrl * 2 * NWORLD / wall / 1e6:5.2f} M steps/s | height error after {seconds:.0f} s: "
          f"median {np.median(err) * 100:.2f} cm, max {err.max() * 100:.2f} cm")
    return d.qpos.numpy()


qA, qB, qC = run("A"), run("B"), run("C")
print(f"largest qpos difference A vs B: {np.abs(qA - qB).max():.2e}, B vs C: {np.abs(qB - qC).max():.2e}")
