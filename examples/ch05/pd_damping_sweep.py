"""Choosing kd: sweep the damping ratio of a PD + gravity-compensation controller."""
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

HERE = Path(__file__).parent
model = mujoco.MjModel.from_xml_path(str(HERE / "pendulum.xml"))
TARGET, KP = 1.0, 40.0

# Effective inertia of the joint = the 1x1 mass matrix M (lesson 3.x: mj_fullM).
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
M = np.zeros((model.nv, model.nv))
mujoco.mj_fullM(model, data, M)
inertia = M[0, 0]
kd_crit = 2 * np.sqrt(KP * inertia)
print(f"joint inertia I = {inertia:.4f} kg m^2, critical kd = 2*sqrt(kp*I) = {kd_crit:.2f}")
print(f"natural frequency sqrt(kp/I) = {np.sqrt(KP / inertia):.1f} rad/s")

fig, ax = plt.subplots(figsize=(6.4, 3.8))
colors = ["#ec4647", "#f47230", "#257de0", "#6a4ce2"]
for zeta, color in zip([0.2, 0.5, 1.0, 2.0], colors):
    kd = zeta * kd_crit
    data = mujoco.MjData(model)
    t, q = [], []
    while data.time < 2.0:
        data.ctrl[0] = KP * (TARGET - data.qpos[0]) - kd * data.qvel[0] + data.qfrc_bias[0]
        mujoco.mj_step(model, data)
        t.append(data.time)
        q.append(data.qpos[0])
    q = np.array(q)
    outside = np.nonzero(np.abs(q - TARGET) > 0.02)[0]
    print(f"zeta={zeta:3.1f}  kd={kd:5.2f}  overshoot={max(0, q.max() - TARGET) * 100:5.1f} %"
          f"  settling(2%)={t[outside[-1]]:.2f} s")
    ax.plot(t, q, color=color, lw=2, label=f"ζ = {zeta} (kd = {kd:.2f})")
ax.axhline(TARGET, color="#666666", ls="--", lw=1)
ax.set_xlabel("time [s]")
ax.set_ylabel("angle [rad]")
ax.grid(color="#e7e7e7")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(HERE.parents[1] / "site" / "img" / "ch05" / "pd_damping_sweep.png", dpi=110)
