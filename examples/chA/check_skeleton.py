"""Load the annotated MJCF skeleton from appendix A.1 and show what it compiled into."""
from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "mjcf_skeleton.xml"))
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
mujoco.mj_step(model, data, nstep=500)
print(f"nbody={model.nbody} njnt={model.njnt} ngeom={model.ngeom} nu={model.nu} nsensor={model.nsensor}")
print(f"nq={model.nq} = 1 (hinge) + 7 (free joint);  nv={model.nv} = 1 + 6")
print("hinge range in radians:", model.jnt_range[0].round(4), "(XML said -90 90 degrees)")
print("after 1 s: q1 =", data.sensor("q1").data.round(3), " ball z =", data.body("ball").xpos[2].round(3))
