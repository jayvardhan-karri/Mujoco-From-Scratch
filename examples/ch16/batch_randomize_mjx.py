"""Lesson 16.5: the same mass/motor randomization in MJX (JAX) - vmap over the *model*.

In MJX there is no nworld: you write the code for one world and jax.vmap batches it.
To give every world its own parameters, you vmap over a model whose fields have a
leading batch dimension, using in_axes to say which fields are batched.
Runs on the CPU here (JAX on Windows is CPU-only).
"""
import time

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

import gpu_utils as gu

NWORLD = 256
mjm = mujoco.MjModel.from_xml_path(str(gu.QUAD_XML))
mjd = mujoco.MjData(mjm)
mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
quad = mjm.body("quad").id
model = mjx.put_model(mjm)
data = mjx.put_data(mjm, mjd)

rng = np.random.default_rng(2)
mass_scale = jnp.array(rng.uniform(0.8, 1.3, NWORLD))
gain_scale = jnp.array(rng.uniform(0.85, 1.15, NWORLD))


def randomized_fields(ms, gs):
    """One world's new values of the three fields we randomize."""
    return {"body_mass": model.body_mass.at[quad].multiply(ms),
            "body_inertia": model.body_inertia.at[quad].multiply(ms),
            "actuator_gainprm": model.actuator_gainprm.at[:, 0].multiply(gs)}


fields = jax.vmap(randomized_fields)(mass_scale, gain_scale)  # each now (NWORLD, ...)
models = model.tree_replace(fields)                           # only these 3 fields are batched
in_axes = jax.tree_util.tree_map(lambda x: None, model)      # None = shared by all worlds
in_axes = in_axes.tree_replace({name: 0 for name in fields})  # 0 = batched along axis 0
print("body_mass:", models.body_mass.shape, "| shared timestep:", models.opt.timestep.shape)


def fly(m):
    d = jax.lax.fori_loop(0, 250, lambda i, d: mjx.step(m, d), data)   # 0.5 s
    return d.qpos[2]


fly_batch = jax.jit(jax.vmap(fly, in_axes=(in_axes,)))
t0 = time.perf_counter()
z = np.asarray(fly_batch(models))
print(f"{NWORLD} worlds x 250 steps incl. compile: {time.perf_counter() - t0:.1f} s")
a = 4 * 2.241585 * np.asarray(gain_scale) / (np.asarray(mass_scale) * mjm.body_subtreemass[quad]) - 9.81
z_pred = 1.0 + 0.5 * a * 0.5 * (0.5 + mjm.opt.timestep)
print(f"final height: min {z.min():.3f} m, max {z.max():.3f} m, "
      f"largest |simulated - predicted| {np.abs(z - z_pred).max() * 1000:.3f} mm")
