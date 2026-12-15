"""Solid vs. hollow ball rolling down a slope (lesson 2.7)."""
from pathlib import Path

import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "rolling_race.xml"))
data = mujoco.MjData(model)

for name in ["solid", "hollow"]:
    print(f"{name:6s} mass = {model.body(name).mass[0]:.2f} kg, "
          f"inertia = {model.body(name).inertia[0]:.5f} kg m^2")

mujoco.mj_forward(model, data)
start = {name: data.body(name).xpos.copy() for name in ["solid", "hollow"]}

while data.time < 1.0:
    mujoco.mj_step(model, data)
    step = round(data.time / model.opt.timestep)
    if step % 125 == 0:                                         # every 0.25 s
        d_solid = np.linalg.norm(data.body("solid").xpos - start["solid"])
        d_hollow = np.linalg.norm(data.body("hollow").xpos - start["hollow"])
        print(f"t = {data.time:4.2f} s   solid {d_solid:.3f} m   hollow {d_hollow:.3f} m")

g_sin = 9.81 * np.sin(np.radians(15))
print(f"theory at t = 1 s: solid {0.5 * g_sin * 5 / 7:.3f} m, hollow {0.5 * g_sin * 3 / 5:.3f} m")
