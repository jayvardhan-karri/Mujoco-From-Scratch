"""dronescene.py - the chapter 17 test world and a hands-free autopilot.

The chapter-11 quadrotor (examples/ch11/quadrotor.xml + quadlib.py) flies a
"lazy eight" around four coloured pillars, so every viewer demo has something
moving without anyone touching the keyboard. Import it with:
    import dronescene as ds
"""
import sys
import threading
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
IMG = ROOT / "site" / "img" / "ch17"
sys.path.insert(0, str(ROOT / "examples" / "ch11"))
import quadlib as ql  # noqa: E402  (the chapter-11 drone toolbox)

PILLARS = [((0.0, 2.6), (0.85, 0.3, 0.25, 1)), ((0.0, -2.6), (0.25, 0.5, 0.85, 1)),
           ((4.6, 0.0), (0.95, 0.75, 0.2, 1)), ((-4.6, 0.0), (0.3, 0.75, 0.4, 1))]


def load_world(path=ql.HERE / "quadrotor.xml"):
    """quadrotor.xml + four pillars, reset to the hover keyframe."""
    spec = mujoco.MjSpec.from_file(str(path))
    for i, ((x, y), rgba) in enumerate(PILLARS):
        spec.worldbody.add_geom(name=f"pillar{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                                pos=[x, y, 1.25], size=[0.2, 1.25, 0], rgba=rgba)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("hover").id)
    mujoco.mj_forward(model, data)
    return model, data


def wait_for_viewer(timeout=5.0):
    """Block until the passive viewer's own thread has finished closing its window.

    Leaving the `with launch_passive(...)` block asks the window to close, but the
    viewer thread needs a moment to tidy up. If Python exits during that moment the
    process can crash on the way out (Windows exit code -1073741819).
    """
    for thread in threading.enumerate():
        if thread.daemon and "_launch_internal" in thread.name:   # launch_passive's thread
            thread.join(timeout)


def eight(t, period=12.0):
    """Reference on a figure eight: position, velocity, acceleration, yaw."""
    w = 2 * np.pi / period
    ramp = min(t / 3.0, 1.0)                       # ease in over the first 3 s
    a = np.array([3.0, 1.5, 0.3]) * ramp
    pos = np.array([a[0] * np.sin(w * t), a[1] * np.sin(2 * w * t), 1.5 + a[2] * np.sin(w * t)])
    vel = np.array([a[0] * w * np.cos(w * t), 2 * a[1] * w * np.cos(2 * w * t),
                    a[2] * w * np.cos(w * t)])
    acc = np.array([-a[0] * w**2 * np.sin(w * t), -4 * a[1] * w**2 * np.sin(2 * w * t),
                    -a[2] * w**2 * np.sin(w * t)])
    yaw = np.arctan2(vel[1], vel[0])               # nose along the direction of travel
    return pos, vel, acc, yaw


class Autopilot:
    """Flies the drone along eight() with the chapter-11 FlightController."""

    def __init__(self, model, dt=0.004):
        self.ctrl = ql.FlightController(model, dt=dt)
        self.n_sub = round(dt / model.opt.timestep)   # physics steps per control step
        self.offset = np.zeros(3)                      # shift the whole path (e.g. from keys)
        self.target = np.zeros(3)
        self._yaw = 0.0

    def step(self, model, data):
        """One control step (4 ms): compute rotor thrusts, then step the physics."""
        pos, vel, acc, yaw = eight(data.time)
        # unwrap the heading so it never jumps by 2 pi
        self._yaw += (yaw - self._yaw + np.pi) % (2 * np.pi) - np.pi
        pos = pos + self.offset
        self.target = pos
        data.ctrl[:] = self.ctrl.update(ql.read_state(data), pos, vel, acc, self._yaw)
        mujoco.mj_step(model, data, self.n_sub)
