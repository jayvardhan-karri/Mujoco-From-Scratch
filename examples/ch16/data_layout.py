# check_site: skip   (uses the GPU; run it with tools/run_heavy.py)
"""Lesson 16.1: what "one model, many worlds" looks like in memory, in MuJoCo Warp and in MJX."""
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import warp as wp

wp.config.log_level = wp.LOG_WARNING     # no line per compiled GPU module
import mujoco_warp as mjw  # noqa: E402
from mujoco import mjx  # noqa: E402

XML = Path(__file__).resolve().parent / "quadrotor_gpu.xml"
NWORLD = 4096
m = mujoco.MjModel.from_xml_path(str(XML))
d = mujoco.MjData(m)
print(f"CPU   MjData.qpos       {d.qpos.shape}  {d.qpos.dtype}   (one world)")

# MuJoCo Warp: one Model shared by all worlds, one Data whose arrays start with the world index
mw = mjw.put_model(m)
dw = mjw.make_data(m, nworld=NWORLD, nconmax=8, njmax=32)
print(f"Warp  data.qpos         {dw.qpos.shape}  {dw.qpos.dtype.__name__}  on {dw.qpos.device}")
print(f"Warp  data.ctrl         {dw.ctrl.shape}")
print(f"Warp  data.sensordata   {dw.sensordata.shape}")
print(f"Warp  model.body_mass   {mw.body_mass.shape}   <- leading 1: shared by every world")
mw_dr = mjw.put_model(m, batch_sizes={"body_mass": NWORLD})
print(f"Warp  model.body_mass   {mw_dr.body_mass.shape}   <- with batch_sizes: one row per world")

# MJX: the same idea, but the batch dimension is added by jax.vmap
mx = mjx.put_model(m)
batch = jax.vmap(lambda i: mjx.make_data(mx))(jnp.arange(NWORLD))
print(f"MJX   batch.qpos        {batch.qpos.shape}  {batch.qpos.dtype}  on {batch.qpos.devices()}")
print(f"MJX   model.body_mass   {mx.body_mass.shape}   <- not batched unless you vmap over it")
