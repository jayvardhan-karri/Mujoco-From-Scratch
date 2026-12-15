"""Lesson 16.3: "unsupported" is not always an error. Three ways the chapter-11 drone behaves differently in MJX.

Runs on the CPU (plain MuJoCo vs MJX's JAX implementation); no GPU needed.
"""
from pathlib import Path

import jax
import mujoco
from mujoco import mjx

XML = Path(__file__).resolve().parents[1] / "ch11" / "quadrotor.xml"


def compare(spec, label, what):
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    try:
        mx = mjx.put_model(m)
    except NotImplementedError as err:
        print(f"{label:34s} MJX put_model: NotImplementedError: {err}")
        return
    dx = jax.jit(mjx.forward)(mx, mjx.put_data(m, d))
    print(f"{label:34s} CPU {what(d):8.4f}   MJX {what(dx):8.4f}")


# 1) Wind + drag with the implicitfast integrator of the ch11 model: refused outright.
spec = mujoco.MjSpec.from_file(str(XML))
spec.option.density, spec.option.wind = 1.2, [5.0, 0.0, 0.0]
compare(spec, "wind, implicitfast", lambda d: d.qfrc_passive[0])

# 2) Same with Euler, and the hub using the ellipsoid fluid model of lesson 11.8: silently different.
spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
compare(spec, "wind, Euler, inertia-box model", lambda d: d.qfrc_passive[0])
spec.geom("hub").fluid_ellipsoid = 1                    # = fluidshape="ellipsoid" in XML
compare(spec, "wind, Euler, ellipsoid model", lambda d: d.qfrc_passive[0])

# 3) The rangefinder looking down at a cylinder (a 0.5 m pillar under the drone): MJX's rays skip cylinders.
spec = mujoco.MjSpec.from_file(str(XML))
spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.2, 0.25, 0], pos=[0, 0, 0.25],
                        contype=0, conaffinity=0)       # no collisions: only the ray should see it
compare(spec, "rangefinder over a cylinder", lambda d: d.sensordata[-1])
