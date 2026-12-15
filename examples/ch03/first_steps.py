from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "falling_box.xml"))
data = mujoco.MjData(model)

print("timestep =", model.opt.timestep, "s")
for i in range(5):
    mujoco.mj_step(model, data)          # advance the world by ONE timestep
    print(f"step {i + 1}: time = {data.time:.3f} s   z = {data.qpos[2]:.6f} m   "
          f"vz = {data.qvel[2]:+.4f} m/s")
