from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

HERE = Path(__file__).parent
IMG = HERE.parents[1] / "site" / "img" / "ch03"

model = mujoco.MjModel.from_xml_path(str(HERE / "pendulum.xml"))
model.opt.timestep = 0.01                  # a coarse step makes the differences visible
data = mujoco.MjData(model)
n_steps = round(20.0 / model.opt.timestep)

integrators = {
    "Euler": mujoco.mjtIntegrator.mjINT_EULER,
    "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
    "RK4": mujoco.mjtIntegrator.mjINT_RK4,
}
styles = [("#257de0", "-"), ("#f47230", "--"), ("#00b894", "-")]   # implicitfast dashed

fig, ax = plt.subplots(figsize=(6, 3.4))
for (name, integrator), (color, dash) in zip(integrators.items(), styles):
    model.opt.integrator = integrator
    mujoco.mj_resetData(model, data)
    data.qpos[0] = 1.0
    t = np.zeros(n_steps)
    energy = np.zeros(n_steps)
    for i in range(n_steps):
        mujoco.mj_step(model, data)
        t[i] = data.time
        energy[i] = data.energy[0] + data.energy[1]
    drift = energy[-1] - energy[0]
    print(f"{name:13s} energy change over 20 s: {drift:+.4f} J")
    ax.plot(t, energy - energy[0], color=color, linewidth=2, linestyle=dash, label=name)

ax.set_xlabel("time [s]")
ax.set_ylabel("total energy - initial [J]")
ax.set_title("Energy error, dt = 0.01 s (no damping)")
ax.set_ylim(-0.09, 0.12)
ax.legend(loc="upper center", ncol=3)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(IMG / "integrators_energy.png", dpi=110)
print("saved integrators_energy.png")
