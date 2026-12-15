"""Lesson 13.5: MJX basics -- put_model/put_data, jit, vmap over a batch, and a gradient.

Runs on the CPU here (JAX on Windows is CPU-only); the same code runs on a GPU under Linux/WSL2.
"""
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx

X2 = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie" / "skydio_x2" / "x2.xml"
mj_model = mujoco.MjModel.from_xml_path(str(X2))         # drone only, no floor
mj_data = mujoco.MjData(mj_model)
mujoco.mj_resetDataKeyframe(mj_model, mj_data, 0)         # 'hover' keyframe: z = 0.3 m
print("JAX devices:", jax.devices())

model = mjx.put_model(mj_model)                           # copy the model into JAX arrays
data = mjx.put_data(mj_model, mj_data)                    # copy the state into JAX arrays


def fly(thrust, nsteps=50):
    """Set all four motors to `thrust` newtons, simulate nsteps (0.5 s), return final height."""
    d = data.replace(ctrl=jnp.full(4, thrust))
    d = jax.lax.fori_loop(0, nsteps, lambda i, d: mjx.step(model, d), d)
    return d.qpos[2]


fly_jit = jax.jit(fly)                                    # compile one drone
fly_batch = jax.jit(jax.vmap(fly))                        # compile a whole batch of drones

t0 = time.perf_counter()
print(f"one drone, 3.2496 N: z = {fly_jit(3.2496):.4f} m  "
      f"(first call incl. compile: {time.perf_counter() - t0:.1f} s)")

thrusts = jnp.linspace(3.0, 3.5, 1024)                   # 1024 drones, different thrusts
z = fly_batch(thrusts).block_until_ready()                # first call compiles
t0 = time.perf_counter()
z = fly_batch(thrusts).block_until_ready()
dt = time.perf_counter() - t0
print(f"1024 drones x 50 steps in {dt:.3f} s -> {1024 * 50 / dt:,.0f} steps/s on CPU")
print("final heights for thrust 3.0 / 3.25 / 3.5 N:", [round(float(z[i]), 3) for i in (0, 511, 1023)])

# MJX is differentiable: how much higher does the drone end up per extra newton of thrust?
dz_dthrust = jax.grad(fly)(3.2496)
print(f"d(height after 0.5 s) / d(thrust per motor) = {dz_dthrust:.4f} m/N")
