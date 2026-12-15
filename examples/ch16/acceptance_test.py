"""Lesson 16.6: practical acceptance tests for a GPU simulation, judged against the CPU.

Smooth systems  -> trajectory test: every world stays close to its CPU twin.
Chaotic systems -> statistics test: single worlds may end up anywhere, but the DISTRIBUTION of
                   outcomes over many worlds must match the CPU's - as closely as a second, different
                   set of worlds would (estimated with the bootstrap).
Reads runs/compare_<system>.npz from compare_backends.py. No GPU needed.
"""
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parent / "runs"
QUANTILES = (10, 50, 90)


def trajectory_test(ref, test, tol):
    """Pass if the worst error over all worlds and all times is below tol."""
    worst = np.abs(test - ref).max()
    return worst < tol, f"worst error {worst:.1e} (tolerance {tol:.0e})"


def distribution_test(ref, test, nboot=300, k=3.0, floor=0.001):
    """Final outcomes (worlds x quantities): compare the 10/50/90 % quantiles of every quantity.

    How much can a quantile change just because a different set of worlds was simulated? The
    bootstrap answers it: resample the reference worlds with replacement many times and look at the
    spread (standard error, SE) of the quantile. A gap larger than k SE (and than `floor` metres)
    is more than sampling noise.
    """
    rng = np.random.default_rng(0)
    q_ref = np.percentile(ref, QUANTILES, axis=0)
    boot = [np.percentile(ref[rng.integers(0, len(ref), len(ref))], QUANTILES, axis=0)
            for _ in range(nboot)]                         # quantiles of resampled world sets
    se = np.maximum(np.std(boot, axis=0), floor / k)
    gap = np.abs(np.percentile(test, QUANTILES, axis=0) - q_ref)
    worst = np.unravel_index(np.argmax(gap / se), gap.shape)
    ok = (gap < k * se).all()
    return ok, (f"largest gap {(gap / se).max():4.1f} SE "
                f"({gap[worst] * 1000:.1f} mm, allowed {k * se[worst] * 1000:.1f} mm)")


TESTS = {"pendulum": "trajectory", "quadrotor": "trajectory", "boxes": "distribution", "go2": "distribution"}

for system, kind in TESTS.items():
    r = np.load(RUNS / f"compare_{system}.npz")
    for backend in ("warp", "mjx"):
        assert np.isfinite(r[backend]).all(), f"{system}/{backend}: NaN or Inf!"
        if kind == "trajectory":
            ok, why = trajectory_test(r["cpu"], r[backend], tol=1e-3)
        else:
            ok, why = distribution_test(r["cpu"][:, -1], r[backend][:, -1])   # final positions
        print(f"{system:9s} {backend:4s} {kind:12s} {'PASS' if ok else 'FAIL'}  {why}")
    if kind == "distribution":                    # what would a trajectory test have said?
        ok, why = trajectory_test(r["cpu"], r["warp"], 1e-3)
        print(f"{system:9s} warp trajectory    {'PASS' if ok else 'FAIL'}  {why}  <- the wrong test here")
