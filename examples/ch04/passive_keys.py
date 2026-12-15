"""Passive viewer with our own keys: Space = pause, Right arrow = step, Delete = reset."""
import time
from pathlib import Path

import mujoco
import mujoco.viewer

XML_PATH = Path(__file__).parent / "demo_scene.xml"

# GLFW key codes (letters/digits use their ASCII code, special keys are >= 256).
KEY_SPACE, KEY_DELETE, KEY_RIGHT = 32, 261, 262

model = mujoco.MjModel.from_xml_path(str(XML_PATH))
data = mujoco.MjData(model)

paused = False
step_once = False
reset_requested = False


def key_callback(keycode):
    """Called by the viewer, on the viewer's thread, for every key press."""
    global paused, step_once, reset_requested
    if keycode == KEY_SPACE:
        paused = not paused
        print("paused" if paused else "running")
    elif keycode == KEY_RIGHT and paused:
        step_once = True
    elif keycode == KEY_DELETE:
        reset_requested = True   # only set a flag: the main loop does the work


with mujoco.viewer.launch_passive(model, data, key_callback=key_callback,
                                  show_left_ui=False, show_right_ui=False) as viewer:
    while viewer.is_running():
        if reset_requested:
            mujoco.mj_resetData(model, data)
            mujoco.mj_forward(model, data)
            reset_requested = False
        if not paused or step_once:
            mujoco.mj_step(model, data)
            step_once = False
        viewer.sync()
        time.sleep(model.opt.timestep)
