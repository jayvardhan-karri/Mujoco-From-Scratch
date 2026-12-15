# check_site: skip   (runs four systems on CPU, MuJoCo Warp and MJX; a few minutes with compilation)
"""Lesson 16.6: run the SAME initial states and controls on CPU MuJoCo, MuJoCo Warp and MJX.

    .venv\\Scripts\\python.exe tools\\run_heavy.py examples\\ch16\\compare_backends.py [system ...]

systems: pendulum, quadrotor (smooth, no contacts), boxes, go2 (contact-rich);
optional: go2_converged (the Go2 with 50 solver iterations instead of scene_mjx.xml's 1).
For every system it saves runs/compare_<system>.npz with the recorded positions of
  cpu        - MuJoCo, float64 (the reference)
  cpu_nudged - MuJoCo, float64, initial state changed by ~1e-7 (as much as float32 rounding)
  warp, warp2- MuJoCo Warp, float32, run twice with identical inputs
  warp_det(2)- MuJoCo Warp with m.opt.deterministic = ALL, also run twice
  mjx        - MJX (JAX), float32, on the CPU
plot_divergence.py turns these files into the lesson's figures, acceptance_test.py into a verdict.
"""
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

import gpu_utils as gu
mjw = gu.mjw

NWORLD, RECORD_EVERY = 128, 10
OUT = Path(__file__).resolve().parent / "runs"

PENDULUM = """<mujoco><option timestep="0.002"/>
  <worldbody><body><joint name="hinge" type="hinge" axis="0 1 0" damping="0.01"/>
    <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.02" mass="1"/></body></worldbody></mujoco>"""

BOXES = """<mujoco><option timestep="0.002"/>
  <worldbody><geom type="plane" size="0 0 0.05"/>
    """ + "\n    ".join(f'<body pos="{0.15 * i} 0 {0.3 + 0.25 * i}"><freejoint/>'
                       f'<geom type="box" size="0.05 0.04 0.03" mass="0.2"/></body>' for i in range(4)) + """
  </worldbody></mujoco>"""


def random_quat(rng, n, max_angle):
    axis = rng.normal(size=(n, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    angle = rng.uniform(0, max_angle, (n, 1))
    return np.hstack([np.cos(angle / 2), axis * np.sin(angle / 2)])


def setup(system, rng):
    """Model, initial qpos/qvel (NWORLD rows), ctrl (NWORLD, nu), steps, and which qpos to compare."""
    if system == "pendulum":
        mjm = mujoco.MjModel.from_xml_string(PENDULUM)
        qpos = rng.uniform(-2.5, 2.5, (NWORLD, 1))
        return mjm, qpos, rng.uniform(-1, 1, (NWORLD, 1)), np.zeros((NWORLD, 0)), 2500, [0]
    if system == "quadrotor":
        mjm = mujoco.MjModel.from_xml_path(str(gu.QUAD_XML))
        qpos = np.tile(mjm.key_qpos[0], (NWORLD, 1))
        qpos[:, 2] = 20.0                                         # high above the floor: no contacts
        qpos[:, 3:7] = random_quat(rng, NWORLD, 0.3)
        ctrl = rng.uniform(2.15, 2.35, (NWORLD, 4))              # unequal motors: it tumbles slowly
        return mjm, qpos, np.zeros((NWORLD, mjm.nv)), ctrl, 1000, [0, 1, 2]
    if system == "boxes":
        mjm = mujoco.MjModel.from_xml_string(BOXES)
        qpos = np.tile(mjm.qpos0, (NWORLD, 1))
        for b in range(4):
            qpos[:, 7 * b + 3:7 * b + 7] = random_quat(rng, NWORLD, np.pi)
        qvel = np.zeros((NWORLD, mjm.nv))
        for b in range(4):                                        # thrown hard: 1.5 m/s, 8 rad/s
            qvel[:, 6 * b:6 * b + 3] = rng.normal(0, 1.5, (NWORLD, 3))
            qvel[:, 6 * b + 3:6 * b + 6] = rng.normal(0, 8.0, (NWORLD, 3))
        return mjm, qpos, qvel, np.zeros((NWORLD, 0)), 1500, [7 * b + k for b in range(4) for k in range(3)]
    if system in ("go2", "go2_converged"):
        mjm = mujoco.MjModel.from_xml_path(str(gu.MENAGERIE / "unitree_go2" / "scene_mjx.xml"))
        if system == "go2_converged":                             # let the solver converge
            mjm.opt.iterations, mjm.opt.ls_iterations = 50, 20
        qpos = np.tile(mjm.key_qpos[0], (NWORLD, 1))
        qpos[:, 2] = 0.65                                         # dropped from 0.4 m higher,
        qpos[:, 3:7] = random_quat(rng, NWORLD, 1.0)              # tilted up to 57 degrees
        qpos[:, 7:] += rng.uniform(-0.5, 0.5, (NWORLD, 12))       # random leg pose
        ctrl = np.tile(mjm.key_ctrl[0], (NWORLD, 1))               # servos pull towards 'home'
        return mjm, qpos, np.zeros((NWORLD, mjm.nv)), ctrl, 1500, [0, 1, 2]
    raise ValueError(system)


def run_cpu(mjm, qpos, qvel, ctrl, nstep):
    out = []
    d = mujoco.MjData(mjm)
    for w in range(NWORLD):
        mujoco.mj_resetData(mjm, d)
        d.qpos[:], d.qvel[:], d.ctrl[:] = qpos[w], qvel[w], ctrl[w]
        if mjm.na:
            d.act[:] = ctrl[w]                                    # motors already spun up
        rec = []
        for k in range(nstep):
            mujoco.mj_step(mjm, d)
            if (k + 1) % RECORD_EVERY == 0:
                rec.append(d.qpos.copy())
        out.append(rec)
    return np.array(out)                                          # (NWORLD, nrec, nq)


def run_warp(mjm, qpos, qvel, ctrl, nstep, deterministic=False):
    m, d = gu.make_batch(mjm, NWORLD, nconmax=64, njmax=256)
    solver_limits = int(mjw.OverflowType.ITERATIONS | mjw.OverflowType.LS_ITERATIONS)
    m.opt.warn_overflow &= ~solver_limits                         # GPU models use few iterations
    if deterministic:
        m.opt.deterministic = int(mjw.DeterminismType.ALL)
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    if mjm.nu:
        d.ctrl.assign(ctrl)
    if mjm.na:
        d.act.assign(ctrl)
    graph = gu.capture(m, d, nsub=RECORD_EVERY)
    rec = []
    for _ in range(nstep // RECORD_EVERY):
        gu.wp.capture_launch(graph)                               # RECORD_EVERY steps
        rec.append(d.qpos.numpy())
    overflow = d.overflow.numpy()
    if (overflow & ~solver_limits).any():                         # a buffer overflowed: results invalid
        print("  WARNING: Warp overflow flags", np.unique(overflow))
    return np.stack(rec, axis=1)


def run_warp_det(*args):
    return run_warp(*args, deterministic=True)


def run_mjx(mjm, qpos, qvel, ctrl, nstep):
    model = mjx.put_model(mjm)
    data0 = mjx.make_data(model)

    def rollout(q, v, u):
        d = data0.replace(qpos=q, qvel=v, ctrl=u, act=u if mjm.na else data0.act)

        def chunk(d, _):
            d = jax.lax.fori_loop(0, RECORD_EVERY, lambda i, d: mjx.step(model, d), d)
            return d, d.qpos
        return jax.lax.scan(chunk, d, None, length=nstep // RECORD_EVERY)[1]

    f = jax.jit(jax.vmap(rollout))
    return np.asarray(f(jnp.asarray(qpos, jnp.float32), jnp.asarray(qvel, jnp.float32),
                        jnp.asarray(ctrl, jnp.float32)))


def main(systems):
    OUT.mkdir(exist_ok=True)
    for system in systems:
        rng = np.random.default_rng(16)
        mjm, qpos, qvel, ctrl, nstep, cols = setup(system, rng)
        nudge = qpos + rng.normal(0, 1e-7, qpos.shape)
        print(f"{system}: nq={mjm.nq}, {NWORLD} worlds x {nstep} steps of {mjm.opt.timestep} s")
        res = {}
        for name, fn, args in [("cpu", run_cpu, (qpos,)), ("cpu_nudged", run_cpu, (nudge,)),
                               ("warp", run_warp, (qpos,)), ("warp2", run_warp, (qpos,)),
                               ("warp_det", run_warp_det, (qpos,)), ("warp_det2", run_warp_det, (qpos,)),
                               ("mjx", run_mjx, (qpos,))]:
            t0 = time.perf_counter()
            res[name] = fn(mjm, *args, qvel, ctrl, nstep)[:, :, cols]
            print(f"  {name:10s} done in {time.perf_counter() - t0:6.1f} s")
        t = np.arange(1, nstep // RECORD_EVERY + 1) * RECORD_EVERY * mjm.opt.timestep
        np.savez(OUT / f"compare_{system}.npz", t=t, **res)
        for name in ("cpu_nudged", "warp", "mjx"):
            err = np.abs(res[name] - res["cpu"]).max(axis=2)          # (NWORLD, nrec)
            print(f"  {name:10s} vs cpu: median error at end {np.median(err[:, -1]):.1e}, "
                  f"worst world {err[:, -1].max():.1e}")
        print(f"  warp vs warp2 (same inputs!): {np.abs(res['warp'] - res['warp2']).max():.1e}, "
              f"deterministic: {np.abs(res['warp_det'] - res['warp_det2']).max():.1e}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["pendulum", "quadrotor", "boxes", "go2"])
