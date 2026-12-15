"""Lesson 13.4: plot learning curves of the two hover runs (absolute vs residual actions)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
IMG = HERE.parents[1] / "site" / "img" / "ch13"


def load_monitor(folder):
    """Read all Monitor CSVs (columns r = return, l = length, t = wall time) into one curve."""
    rows = np.vstack([np.loadtxt(f, delimiter=",", skiprows=2, ndmin=2)
                      for f in sorted(Path(folder).glob("*.monitor.csv"))])
    rows = rows[np.argsort(rows[:, 2])]               # sort all episodes by finishing time
    return np.cumsum(rows[:, 1]), rows[:, 0]          # (env steps so far, episode return)


fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
for mode, color in [("absolute", "tab:orange"), ("residual", "tab:blue")]:
    run_dir = HERE / "runs" / f"hover_{mode}"
    # Training episodes, from the Monitor CSV files (stochastic policy, with exploration noise)
    x, y = load_monitor(run_dir / "monitor")
    window = 200
    smooth = np.convolve(y, np.ones(window) / window, mode="valid")
    ax[0].plot(x[window - 1:] / 1e6, smooth, color=color, label=mode)
    # Periodic evaluations from EvalCallback (deterministic policy, 10 episodes each)
    ev = np.load(run_dir / "evaluations.npz")
    mean, std = ev["results"].mean(axis=1), ev["results"].std(axis=1)
    ax[1].plot(ev["timesteps"] / 1e6, mean, color=color, label=mode)
    ax[1].fill_between(ev["timesteps"] / 1e6, mean - std, mean + std, color=color, alpha=0.2)
    print(f"{mode:8s}: first eval {mean[0]:6.1f}, best eval {mean.max():6.1f} "
          f"at {ev['timesteps'][mean.argmax()]:,} steps, last eval {mean[-1]:6.1f}")

ax[0].set_title("training episodes (smoothed)")
ax[1].set_title("evaluation (deterministic, 10 episodes)")
for a in ax:
    a.set_xlabel("environment steps [millions]")
    a.set_ylabel("episode return")
    a.grid(alpha=0.3)
    a.legend(title="action mode")
fig.tight_layout()
fig.savefig(IMG / "hover_learning_curves.png", dpi=110)
print("saved hover_learning_curves.png")
