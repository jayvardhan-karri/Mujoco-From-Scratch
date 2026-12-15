"""Lesson 16.3: read the feature-support tables straight out of the installed MJX and MuJoCo Warp.

Both packages declare which MuJoCo enum values they implement (mujoco/mjx/_src/types.py and
mujoco_warp/_src/types.py) and check every model against those lists in put_model. This script
prints what each one LACKS, plus the geom-pair collision matrix. Private modules: may move later.
"""
import mujoco
from mujoco.mjx._src import types as mjx_types
from mujoco_warp._src import types as warp_types

import gpulib  # examples/ch16/gpulib.py

CATEGORIES = [("integrator", "mjtIntegrator", "IntegratorType"), ("cone", "mjtCone", "ConeType"),
              ("solver", "mjtSolver", "SolverType"), ("geom type", "mjtGeom", "GeomType"),
              ("transmission", "mjtTrn", "TrnType"), ("actuator dynamics", "mjtDyn", "DynType"),
              ("actuator gain", "mjtGain", "GainType"), ("actuator bias", "mjtBias", "BiasType"),
              ("equality", "mjtEq", "EqType"), ("tendon wrap", "mjtWrap", "WrapType"),
              ("sensor", "mjtSensor", "SensorType"), ("enable flag", "mjtEnableBit", "EnableBit"),
              ("disable flag", "mjtDisableBit", "DisableBit")]
# not real model choices: placeholders, counters and the decorative/abstract geom types used for drawing
SKIP = ("NONE", "UNDEFINED", "mjN", "ARROW", "LINE", "LABEL", "TRIANGLE", "SKIN", "DISC", "GEOM_FLEX", "PLUGIN")


def missing(enum_name, type_name, module):
    supported = {int(v) for v in getattr(module, type_name)}
    names = []
    for name, value in getattr(mujoco, enum_name).__members__.items():
        if int(value) not in supported and not any(s in name for s in SKIP):
            names.append(name.split("_", 1)[1].lower())
    return ", ".join(names) or "-"


print("What each implementation does NOT have (MuJoCo 4.1 enum values missing from its type list)")
for label, enum_name, type_name in CATEGORIES:
    print(f"\n{label}:\n  MJX-JAX lacks: {missing(enum_name, type_name, mjx_types)}"
          f"\n  Warp lacks:    {missing(enum_name, type_name, warp_types)}")

shapes = ["plane", "hfield", "sphere", "capsule", "ellipsoid", "cylinder", "box", "mesh"]
print("\nCollision pairs.  Warp: P = primitive (analytic), C = convex (GJK/EPA).  MJX-JAX: + has one, - none")
print(" " * 10 + "".join(f"{s[:7]:>8s}" for s in shapes))
for i, a in enumerate(shapes):
    cells = []
    for j, b in enumerate(shapes):
        if j < i or (a, b) in [("plane", "plane"), ("plane", "hfield"), ("hfield", "hfield")]:
            cells.append(f"{'':>8s}")
            continue
        w = {"primitive": "P", "convex": "C"}.get(gpulib.warp_collider(a, b), "?")
        x = "+" if gpulib.mjx_has_collider(a, b) else "-"
        cells.append(f"{w + ' ' + x:>8s}")
    print(f"{a:>10s}" + "".join(cells))
