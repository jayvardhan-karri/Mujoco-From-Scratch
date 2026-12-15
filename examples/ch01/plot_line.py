# The smallest useful Matplotlib program: one line plot, labelled, saved as a PNG.
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "site" / "img" / "ch01" / "plot_line.png"

t = np.linspace(0.0, 1.0, 101)          # 101 time points from 0 to 1 s
z = 1.0 - 0.5 * 9.81 * t**2             # free-fall height for each of them

fig, ax = plt.subplots(figsize=(6, 3.5))   # a figure containing one set of axes
ax.plot(t, z, label="free fall from 1 m")
ax.axhline(0.0, color="gray", linewidth=1)  # a horizontal reference line at z = 0
ax.set_xlabel("time t (s)")
ax.set_ylabel("height z (m)")
ax.set_title("Free fall")
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()                       # avoid labels being cut off
fig.savefig(OUT, dpi=110)
print("saved", OUT.name)
# plt.show()   # uncomment to also open the plot in a window
