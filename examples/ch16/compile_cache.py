# check_site: skip   (compiles GPU kernels from scratch: one to a few minutes; run it with tools/run_heavy.py)
"""Lesson 16.7: the kernel cache - what is compiled, when, and what makes Warp compile again.

Uses a brand-new, temporary cache folder (your real cache is not touched) and three child processes:
  1. cold : empty cache -> every kernel the quadrotor needs is compiled
  2. warm : same cache   -> kernels are loaded from disk
  3. warm, but with m.opt.deterministic changed -> only the kernels that depend on it are rebuilt
"""
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def child(cache_dir, deterministic):
    t0 = time.perf_counter()
    import warp as wp
    wp.config.kernel_cache_dir = cache_dir                  # before Warp initialises
    wp.config.log_level = wp.LOG_WARNING
    import mujoco
    import mujoco_warp as mjw
    mjm = mujoco.MjModel.from_xml_path(str(HERE / "quadrotor_gpu.xml"))
    m = mjw.put_model(mjm)
    if deterministic:
        m.opt.deterministic = int(mjw.DeterminismType.ALL)
    d = mjw.make_data(mjm, nworld=1024, nconmax=8, njmax=32)
    t1 = time.perf_counter()
    mjw.step(m, d)
    wp.synchronize()
    t2 = time.perf_counter()
    mjw.step(m, d)
    wp.synchronize()
    t3 = time.perf_counter()
    print(f"{t1 - t0:.1f} {t2 - t1:.2f} {(t3 - t2) * 1e3:.2f}")


if len(sys.argv) == 4 and sys.argv[1] == "--child":
    child(sys.argv[2], sys.argv[3] == "1")
    sys.exit()

with tempfile.TemporaryDirectory() as cache:
    print("temporary kernel cache:", cache)
    for label, det in (("1 cold cache", 0), ("2 warm cache", 0), ("3 warm, deterministic=ALL", 1)):
        out = subprocess.run([sys.executable, __file__, "--child", cache, str(det)],
                             capture_output=True, text=True).stdout.split()
        files = [f for f in Path(cache).rglob("*") if f.is_file()]
        mb = sum(f.stat().st_size for f in files) / 2**20
        print(f"{label:27s}: imports+setup {out[0]:>5s} s, first step {out[1]:>6s} s, "
              f"second step {out[2]:>6s} ms | cache now {len(files)} files, {mb:.0f} MB")
