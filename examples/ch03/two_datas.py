from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "pendulum.xml"))

# Two independent "situations" that share the same rules
small = mujoco.MjData(model)
large = mujoco.MjData(model)
small.qpos[0] = 0.2      # small swing (radians)
large.qpos[0] = 1.5      # large swing

for _ in range(250):     # 250 steps x 0.002 s = 0.5 s
    mujoco.mj_step(model, small)
    mujoco.mj_step(model, large)

print(f"small: t={small.time:.2f}  angle={small.qpos[0]:+.4f}  speed={small.qvel[0]:+.4f}")
print(f"large: t={large.time:.2f}  angle={large.qpos[0]:+.4f}  speed={large.qvel[0]:+.4f}")
