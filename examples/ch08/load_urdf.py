"""Load a URDF directly, see what came across, and save it as MJCF."""
from pathlib import Path

import mujoco

HERE = Path(__file__).parent


def describe(label, model):
    names = [model.body(i).name for i in range(model.nbody)]
    print(f"{label}: bodies {names}, {model.ngeom} geoms, {model.njnt} joints, {model.nu} actuators")


model = mujoco.MjModel.from_xml_path(str(HERE / "urdf" / "two_link.urdf"))
describe("plain URDF     ", model)
print("  joint ranges (rad):", model.jnt_range.tolist())
print("  effort limits -> actuatorfrcrange:", model.jnt_actfrcrange.tolist())
print("  elbow damping:", model.joint("elbow").damping[0])

model = mujoco.MjModel.from_xml_path(str(HERE / "urdf" / "two_link_keepvisual.urdf"))
describe("with <mujoco> tag", model)
print("  geom groups:", model.geom_group.tolist(), " contype:", model.geom_contype.tolist())

out = HERE / "urdf" / "two_link_converted.xml"
mujoco.mj_saveLastXML(str(out), model)       # the model that was loaded LAST, as MJCF
print("saved", out.name, "-", len(out.read_text().splitlines()), "lines")
