"""Lesson 16.1: what changes when a simulator computes in float32 (GPU) instead of float64 (CPU MuJoCo)."""
import numpy as np

# 1) How finely can each type resolve a position? (the gap to the next representable number)
for x in (1.0, 100.0, 10_000.0):
    print(f"near {x:>8,.0f} m: float64 step = {np.spacing(np.float64(x)):.1e} m,"
          f"  float32 step = {np.spacing(np.float32(x)):.1e} m")

# 2) Small increments vanish: a 1 micrometre move at 100 m from the origin
x32, x64 = np.float32(100.0), np.float64(100.0)
print("100 m + 1 um, float32:", x32 + np.float32(1e-6) - x32, " float64:", x64 + 1e-6 - x64)

# 3) Rounding errors accumulate: add the timestep 0.002 s one million times (2000 s of simulated time)
t32, t64 = np.float32(0.0), 0.0
dt32 = np.float32(0.002)
for _ in range(1_000_000):
    t32 += dt32
    t64 += 0.002
print(f"time after 1e6 steps: float32 = {t32:.4f} s, float64 = {t64:.10f} s (exact: 2000)")
