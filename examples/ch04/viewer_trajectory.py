"""Draw a live trajectory trace in the passive viewer with viewer.user_scn."""
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

XML_PATH = Path(__file__).parent / "demo_scene.xml"
model = mujoco.MjModel.from_xml_path(str(XML_PATH))
data = mujoco.MjData(model)

TRAIL_EVERY = 25   # add a trail point every 25 steps (0.05 s)
IDENTITY = np.eye(3).flatten()

with mujoco.viewer.launch_passive(model, data) as viewer:
    with viewer.lock():
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True   # options work here too
    step = 0
    while viewer.is_running() and data.time < 10.0:
        mujoco.mj_step(model, data)
        step += 1
        scn = viewer.user_scn
        if step % TRAIL_EVERY == 0 and scn.ngeom < scn.maxgeom:
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                np.array([0.015, 0, 0]), data.body("ball").xpos.copy(),
                                IDENTITY, np.array([1, 1, 0, 1], np.float32))
            scn.ngeom += 1
        viewer.sync()          # user_scn geoms appear after the next sync
        time.sleep(model.opt.timestep)
    print(f"drew {viewer.user_scn.ngeom} trail markers")
