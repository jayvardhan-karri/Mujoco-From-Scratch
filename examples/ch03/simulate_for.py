from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "falling_box.xml"))
data = mujoco.MjData(model)

duration = 0.4                                   # seconds of simulated time
n_steps = round(duration / model.opt.timestep)   # 0.4 / 0.002 = 200 steps
print("number of steps:", n_steps)

for _ in range(n_steps):
    mujoco.mj_step(model, data)

print(f"time = {data.time:.3f} s, box height = {data.qpos[2]:.3f} m")
print(f"textbook free fall: z = 1 - g t^2 / 2 = {1 - 0.5 * 9.81 * duration**2:.3f} m")
