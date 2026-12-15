"""Lesson 16.6: is MJX's quadrotor difference rounding, or a different algorithm? Switch float64 on and see.

8 tumbling quadrotors (unequal constant thrusts), 2 s, CPU MuJoCo vs MJX, for three integrators,
with JAX in float32 (default) and float64 (jax_enable_x64). Runs on the CPU, no GPU needed.
Run:  .venv\\Scripts\\python.exe tools\\run_heavy.py examples\\ch16\\mjx_integrator_check.py
"""
import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

import gpu_utils as gu

N, NSTEP = 8, 1000
INTEGRATORS = {"implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
               "Euler": mujoco.mjtIntegrator.mjINT_EULER, "RK4": mujoco.mjtIntegrator.mjINT_RK4}
rng = np.random.default_rng(16)
ctrl = rng.uniform(2.15, 2.35, (N, 4))

for name, integrator in INTEGRATORS.items():
    spec = mujoco.MjSpec.from_file(str(gu.QUAD_XML))
    spec.option.integrator = integrator
    mjm = spec.compile()
    qpos = np.tile(mjm.key_qpos[0], (N, 1))
    qpos[:, 2] = 20.0                                       # far above the floor
    cpu = []
    d = mujoco.MjData(mjm)
    for w in range(N):                                      # CPU reference, float64
        mujoco.mj_resetData(mjm, d)
        d.qpos[:], d.ctrl[:], d.act[:] = qpos[w], ctrl[w], ctrl[w]
        mujoco.mj_step(mjm, d, NSTEP)
        cpu.append(d.qpos[:3].copy())
    for x64 in (False, True):
        jax.config.update("jax_enable_x64", x64)            # must be set before put_model
        model = mjx.put_model(mjm)
        data0 = mjx.make_data(model)

        def fly(q, u):
            d = data0.replace(qpos=q, ctrl=u, act=u)
            return jax.lax.fori_loop(0, NSTEP, lambda i, d: mjx.step(model, d), d).qpos[:3]

        dtype = jnp.float64 if x64 else jnp.float32
        out = np.asarray(jax.jit(jax.vmap(fly))(jnp.asarray(qpos, dtype), jnp.asarray(ctrl, dtype)))
        print(f"{name:12s} MJX {'float64' if x64 else 'float32'}: largest position difference "
              f"from the CPU after 2 s = {np.abs(out - np.array(cpu)).max():.1e} m")
