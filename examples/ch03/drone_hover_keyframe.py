from pathlib import Path

import mujoco

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"
model = mujoco.MjModel.from_xml_path(str(MENAGERIE / "skydio_x2" / "scene.xml"))
data = mujoco.MjData(model)

hover = model.key("hover")
print("hover qpos:", hover.qpos)             # free joint: x y z, qw qx qy qz
print("hover ctrl:", hover.ctrl)             # thrust of the four rotors

mujoco.mj_resetDataKeyframe(model, data, hover.id)
for t in (0.5, 1.0, 2.0):
    while data.time < t:
        mujoco.mj_step(model, data)
    print(f"t={data.time:.1f} s  position = {data.qpos[:3].round(4)}")
