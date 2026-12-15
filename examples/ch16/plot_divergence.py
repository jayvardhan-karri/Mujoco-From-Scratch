"""Lesson 16.6: plot how far GPU/MJX trajectories drift from the CPU reference over time.

Reads runs/compare_<system>.npz written by compare_backends.py; writes site/img/ch16/divergence.png.
No GPU needed.
"""
from pathlib import Path

import numpy as np

import gpu_utils as gu

RUNS = Path(__file__).resolve().parent / "runs"
SYSTEMS = [("pendulum", "Pendulum (smooth)", "angle error [rad]"),
           ("quadrotor", "Quadrotor in free flight (smooth)", "position error [m]"),
           ("boxes", "Four boxes thrown on the floor (contacts)", "position error [m]"),
           ("go2", "Go2 dropped and tumbling (contacts)", "base position error [m]")]
CURVES = [("cpu_nudged", "CPU float64, start nudged by 1e-7"), ("warp", "MuJoCo Warp, float32"),
          ("mjx", "MJX (JAX), float32"), ("warp2", "Warp run 2 vs Warp run 1")]

plt = gu.plot_style()
fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.4), sharex=False)
for ax, (system, title, ylabel) in zip(axes.flat, SYSTEMS):
    r = np.load(RUNS / f"compare_{system}.npz")
    for name, label in CURVES:
        ref = r["warp"] if name == "warp2" else r["cpu"]
        err = np.abs(r[name] - ref).max(axis=2)               # (worlds, time): worst coordinate
        err = np.maximum(err, 1e-9)                           # log axis: show 0 as 1e-9
        med, lo, hi = (np.percentile(err, p, axis=0) for p in (50, 10, 90))
        style = {"warp2": "--", "mjx": ":"}.get(name, "-")          # MJX dotted: it may hide behind Warp
        line, = ax.plot(r["t"], med, style, label=label, lw=2.2 if name == "mjx" else 1.8)
        ax.fill_between(r["t"], lo, hi, color=line.get_color(), alpha=0.15, lw=0)
    ax.set_yscale("log")
    ax.set_ylim(1e-9, 10)
    ax.set_title(title)
    ax.set_xlabel("time [s]")
    ax.set_ylabel(ylabel)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout()
fig.savefig(gu.IMG / "divergence.png")
print("saved", gu.IMG / "divergence.png")
