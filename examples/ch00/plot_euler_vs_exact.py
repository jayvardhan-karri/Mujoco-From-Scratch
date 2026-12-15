# Make the figure for lesson 0.2: Euler integration vs. the exact free-fall curve.
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "site" / "img" / "ch00" / "euler_vs_exact.png"
g, z0, duration = -9.81, 10.0, 1.4


def euler(dt):
    ts, zs = [0.0], [z0]
    z, v = z0, 0.0
    for i in range(round(duration / dt)):
        z, v = z + v * dt, v + g * dt
        ts.append((i + 1) * dt)
        zs.append(z)
    return ts, zs


t = np.linspace(0, duration, 200)
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.plot(t, z0 + 0.5 * g * t**2, color="#191919", lw=2, label="exact: z0 + ½ g t²")
for dt, color in [(0.2, "#f47230"), (0.1, "#257de0")]:
    ts, zs = euler(dt)
    ax.plot(ts, zs, "o-", color=color, lw=1.5, ms=5, label=f"Euler, dt = {dt} s")
ax.set_xlabel("time t (s)")
ax.set_ylabel("height z (m)")
ax.set_title("A falling ball: Euler steps vs. the exact answer")
ax.grid(color="#e7e7e7")
ax.legend(frameon=False)
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=110)
print("saved", OUT.name)
