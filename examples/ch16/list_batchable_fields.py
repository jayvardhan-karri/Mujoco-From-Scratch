"""Lesson 16.5: which model fields can differ between worlds? Ask the installed source.

MuJoCo Warp: a Model field can be batched if its declared shape starts with "*"
             (put_model(..., batch_sizes={field: nworld})).
MJX (JAX):   a Model field can be batched with jax.vmap if it is a JAX array; fields
             kept as NumPy arrays are static (they describe the model's structure).
No GPU needed: this only inspects the type declarations.
"""
import dataclasses

from mujoco.mjx._src import types as mjx_types
from mujoco_warp._src import types as mjw_types
from mujoco_warp._src.warp_util import is_array_spec

warp_batchable = [f.name for f in dataclasses.fields(mjw_types.Model)
                  if is_array_spec(f.type) and getattr(f.type, "shape", ())[:1] == ("*",)]
warp_option = [f.name for f in dataclasses.fields(mjw_types.Option)
               if is_array_spec(f.type) and getattr(f.type, "shape", ())[:1] == ("*",)]
mjx_fields = {f.name: f.type for f in dataclasses.fields(mjx_types.Model)}
mjx_static = sorted(n for n, t in mjx_fields.items() if "ndarray" in str(t))
mjx_dynamic = sorted(n for n, t in mjx_fields.items() if "Array" in str(t) and "ndarray" not in str(t))

print(f"MuJoCo Warp: {len(warp_batchable)} batchable Model fields + opt.{', opt.'.join(warp_option)}")
for prefix in ("body_", "dof_", "jnt_", "geom_", "actuator_"):
    print(f"  {prefix}*:", ", ".join(n[len(prefix):] for n in warp_batchable if n.startswith(prefix)))
print(f"\nMJX (JAX): {len(mjx_dynamic)} JAX-array fields (vmap-able), {len(mjx_static)} static NumPy fields")
print("  static examples:", ", ".join([n for n in mjx_static if n.startswith(("geom_", "body_"))][:8]), "...")
for name in ("body_mass", "body_inertia", "geom_friction", "actuator_gainprm", "geom_size", "geom_type", "body_parentid"):
    w = "yes" if name in warp_batchable else "no"
    x = "yes" if name in mjx_dynamic else "no"
    print(f"  {name:18s} Warp batchable: {w:3s}  MJX vmap-able: {x}")
