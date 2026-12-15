"""Lesson 16.7: the error messages (and the silent mistakes) you will meet with MuJoCo Warp.

Each experiment triggers one problem on purpose and prints what you get.
Run:  .venv\\Scripts\\python.exe tools\\run_heavy.py examples\\ch16\\common_errors.py
"""
import mujoco
import numpy as np
import warp as wp

import gpu_utils as gu
mjw = gu.mjw

N = 16
mjm = mujoco.MjModel.from_xml_path(str(gu.QUAD_XML))


def attempt(title, fn):
    try:
        fn()
        print(f"{title}: no error")
    except Exception as err:                                    # show type + first line only
        message = str(err).strip().splitlines()[0].split(" (in function")[0]
        print(f"{title}: {type(err).__name__}: {message[:140]}")


m, d = gu.make_batch(mjm, N, keyframe=0)
attempt("1 batch a structural field", lambda: mjw.put_model(mjm, batch_sizes={"geom_type": N}))
pgs = mujoco.MjModel.from_xml_string('<mujoco><option solver="PGS"/><worldbody/></mujoco>')
attempt("2 unsupported feature", lambda: mjw.put_model(pgs))


def wrong_shape():
    d.qpos.assign(np.arange(N * 6, dtype=np.float32).reshape(N, 6))   # 6 columns, qpos has 7!
    print("   qpos of world 1 is now", d.qpos.numpy()[1])


attempt("3 wrong shape in assign", wrong_shape)
attempt("4 CPU function on GPU data", lambda: mujoco.mj_step(m, d))


def wind_drift(xml_density, replace_after_capture=False):
    """Hover open-loop 1 s in a 5 m/s wind along x, in air (1.225 kg/m^3); return the x drift [m]."""
    mjm.opt.density = xml_density                               # what put_model sees
    m, d = gu.make_batch(mjm, N, keyframe=0)
    m.opt.density = wp.array([1.225], dtype=float)              # air density set on the GPU model
    wind = wp.array(np.tile([5.0, 0.0, 0.0], (N, 1)), dtype=wp.vec3)
    if not replace_after_capture:
        m.opt.wind = wind
    graph = gu.capture(m, d, nsub=250)
    if replace_after_capture:
        m.opt.wind = wind                                       # too late: the graph has the old array
    wp.capture_launch(graph)
    wp.capture_launch(graph)
    return d.qpos.numpy()[0, 0]


print(f"5 wind, done right                  : x drift after 1 s = {wind_drift(1.225):.3f} m")
print(f"6 wind, but no air in the CPU model  : x drift after 1 s = {wind_drift(0.0):.3f} m")
print(f"7 wind array replaced after capture  : x drift after 1 s = {wind_drift(1.225, True):.3f} m")


def copy_during_capture():
    with wp.ScopedCapture():
        mjw.step(m, d)
        d.qpos.numpy()                                          # a GPU -> CPU copy while recording


attempt("8 copy inside a graph capture", copy_during_capture)
