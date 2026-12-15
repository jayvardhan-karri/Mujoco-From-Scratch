from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

HERE = Path(__file__).parent
IMG = HERE.parents[1] / "site" / "img" / "ch03"

model = mujoco.MjModel.from_xml_path(str(HERE / "falling_box.xml"))
data = mujoco.MjData(model)

duration = 1.5
n_steps = round(duration / model.opt.timestep)     # 750 steps

# 1) Pre-allocate: one row per step, filled with zeros
times = np.zeros(n_steps)
heights = np.zeros(n_steps)
velocities = np.zeros(n_steps)

# 2) Fill the rows inside the loop
for i in range(n_steps):
    mujoco.mj_step(model, data)
    times[i] = data.time
    heights[i] = data.qpos[2]          # a single number is always a copy
    velocities[i] = data.qvel[2]

print("logged", heights.shape, "values; lowest height", heights.min().round(4), "m")
print("time of first contact ~", times[np.argmax(heights < 0.1001)].round(3), "s")

# 3) Plot
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(times, heights, color="#257de0", linewidth=2)
ax.set_xlabel("time [s]")
ax.set_ylabel("box centre height z [m]")
ax.set_title("Falling box: height over time")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(IMG / "box_height.png", dpi=110)
print("saved box_height.png")
