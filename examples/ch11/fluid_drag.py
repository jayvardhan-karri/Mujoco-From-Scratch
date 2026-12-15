"""How much force does the wind put on our drone? Three fluid settings compared."""
import mujoco
import numpy as np

import quadlib as ql

print("wind [m/s] |  vacuum  | inertia model | ellipsoid model   (drag force along x [N])")
results = {}
for model_type in ["none", "inertia", "ellipsoid"]:
    model, data = ql.load_quadrotor_in_air(model_type)
    results[model_type] = []
    for wind in [2.0, 5.0, 10.0]:
        model.opt.wind[:] = [wind, 0.0, 0.0]   # wind blowing towards +x
        mujoco.mj_forward(model, data)         # computes forces, does not step
        results[model_type].append(data.qfrc_passive[0])   # fluid forces are passive forces
for i, wind in enumerate([2.0, 5.0, 10.0]):
    print(f"{wind:9.0f}  | {results['none'][i]:7.3f}  | {results['inertia'][i]:12.3f}  |"
          f" {results['ellipsoid'][i]:10.3f}")

# what tilt does the drone need to hold position in 10 m/s of wind?
force = results["ellipsoid"][2]
weight = ql.total_mass(model) * ql.G
print(f"\nto cancel {force:.2f} N the drone leans {np.degrees(np.arctan(force / weight)):.1f} deg"
      " into the wind")
