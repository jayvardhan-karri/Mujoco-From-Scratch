"""A real-time passive-viewer loop with a speed factor (slow motion / fast forward)."""
import time
from pathlib import Path

import mujoco
import mujoco.viewer

XML_PATH = Path(__file__).parent / "demo_scene.xml"
SPEED = 0.5          # 1.0 = real time, 0.5 = half speed, 2.0 = double speed
FRAME_DT = 1 / 60    # draw about 60 frames per second
MAX_LAG = 0.1        # if we fall this far behind (s), stop trying to catch up

model = mujoco.MjModel.from_xml_path(str(XML_PATH))
data = mujoco.MjData(model)
steps_per_frame = max(1, round(SPEED * FRAME_DT / model.opt.timestep))

with mujoco.viewer.launch_passive(model, data) as viewer:
    wall_start, sim_start = time.perf_counter(), data.time
    while viewer.is_running():
        for _ in range(steps_per_frame):
            mujoco.mj_step(model, data)
        viewer.sync()

        target = wall_start + (data.time - sim_start) / SPEED
        wait = target - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        elif -wait > MAX_LAG:
            # Badly behind (slow PC, window dragged, breakpoint...): re-sync
            # the clocks instead of fast-forwarding to catch up.
            wall_start, sim_start = time.perf_counter(), data.time
