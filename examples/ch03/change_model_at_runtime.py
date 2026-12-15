from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "falling_box.xml"))
data = mujoco.MjData(model)


def height_after(seconds):
    """Reset the box to its starting pose, let it fall, return its height (qpos[2])."""
    mujoco.mj_resetData(model, data)          # back to the start (lesson 3.6)
    while data.time < seconds:
        mujoco.mj_step(model, data)
    return data.qpos[2]


print(f"Earth gravity:       z after 0.3 s = {height_after(0.3):.3f} m")

model.opt.gravity[2] = -1.62                  # the Moon
print(f"Moon gravity:        z after 0.3 s = {height_after(0.3):.3f} m")

model.geom("box_geom").rgba = [1, 0, 0, 1]    # red: only changes how it is drawn
print(f"Red box:             z after 0.3 s = {height_after(0.3):.3f} m")

model.body("box").mass = 5.0                  # heavier box...
print(f"5 kg (no setConst):  z after 0.3 s = {height_after(0.3):.3f} m   <-- wrong!")

mujoco.mj_setConst(model, data)               # ...needs derived constants recomputed
print(f"5 kg + mj_setConst:  z after 0.3 s = {height_after(0.3):.3f} m")
