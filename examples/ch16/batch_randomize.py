"""Lesson 16.5: a different drone in every world - per-world mass, inertia and motor strength.

Every world flies the nominal hover thrust open-loop for 0.5 s. Heavier drones and weaker
motors sink, lighter drones and stronger motors climb; we check each world against
z(t) = z0 + a t (t + dt) / 2 (semi-implicit Euler) with its own a = 4 * gain * thrust / mass - g.
Run:  .venv\\Scripts\\python.exe tools\\run_heavy.py examples\\ch16\\batch_randomize.py
"""
import mujoco
import numpy as np

import gpu_utils as gu
mjw = gu.mjw

NWORLD = 4096
rng = np.random.default_rng(2)
mjm = mujoco.MjModel.from_xml_path(str(gu.QUAD_XML))
quad = mjm.body("quad").id

# 1. ask put_model for one row per world in the fields we want to change
m, d = gu.make_batch(mjm, NWORLD, keyframe=0,
                     batch_fields=("body_mass", "body_inertia", "body_subtreemass", "actuator_gainprm"))
print("body_mass on the GPU:", m.body_mass.shape, "| actuator_gainprm:", m.actuator_gainprm.shape)

# 2. download, change the rows in NumPy, upload
mass_scale = rng.uniform(0.8, 1.3, NWORLD)            # +-: payloads, battery sizes
gain_scale = rng.uniform(0.85, 1.15, NWORLD)          # motor strength (all 4 motors alike)
mass, inertia, gain = m.body_mass.numpy(), m.body_inertia.numpy(), m.actuator_gainprm.numpy()
mass[:, quad] *= mass_scale
inertia[:, quad] *= mass_scale[:, None]               # same shape, heavier -> more inertia
gain[:, :, 0] *= gain_scale[:, None]                 # gainprm[0] = force per unit act
m.body_mass.assign(mass)
m.body_inertia.assign(inertia)
m.actuator_gainprm.assign(gain)
mjw.set_const(m, d)                                   # recompute derived fields (subtree mass...)
print("subtree mass of 3 worlds:", np.round(m.body_subtreemass.numpy()[:3, quad], 4))

# 3. fly 0.5 s with the nominal hover thrust (keyframe 0 sets ctrl = act = 2.241585 N)
for _ in range(250):
    mjw.step(m, d)
z = d.qpos.numpy()[:, 2]
force = 4 * 2.241585 * gain_scale                     # total thrust of each world [N]
a = force / (mass_scale * mjm.body_subtreemass[quad]) - 9.81
t, dt = 0.5, mjm.opt.timestep
z_pred = 1.0 + 0.5 * a * t * (t + dt)
print(f"final height: min {z.min():.3f} m, max {z.max():.3f} m")
print(f"largest |simulated - predicted|: {np.abs(z - z_pred).max() * 1000:.3f} mm")
