# check_site: skip   (compiles GPU kernels from scratch: about a minute; run it with tools/run_heavy.py)
"""Lesson 16.1: where the time goes on a GPU -- compiling, launching and copying.

Runs a child process twice with a brand-new, empty Warp kernel cache:
  run 1 = cold cache (every GPU kernel is compiled), run 2 = warm cache (kernels are loaded from disk).
Each child times, for the GPU quadrotor with 4096 worlds:
  the first mjw.step, a normal mjw.step, one CUDA-graph launch, and one step with a controller
  running on the CPU (copy state GPU -> CPU, compute ctrl with NumPy, copy ctrl CPU -> GPU).
"""
import subprocess
import sys
import tempfile
import time
from pathlib import Path

XML = Path(__file__).resolve().parent / "quadrotor_gpu.xml"
NWORLD = 4096


def child(cache_dir):
    t0 = time.perf_counter()
    import mujoco
    import numpy as np
    import warp as wp
    wp.config.kernel_cache_dir = cache_dir          # must be set before Warp initialises
    wp.config.log_level = wp.LOG_WARNING            # no line per compiled kernel module
    import mujoco_warp as mjw

    def timed(fn, n=1, repeat=1):
        """Average time of one fn() call; best of `repeat` tries (the GPU may be shared)."""
        best = float("inf")
        for _ in range(repeat):
            wp.synchronize()
            t = time.perf_counter()
            for _ in range(n):
                fn()
            wp.synchronize()
            best = min(best, (time.perf_counter() - t) / n)
        return best

    m = mujoco.MjModel.from_xml_path(str(XML))
    mw = mjw.put_model(m)
    dw = mjw.make_data(m, nworld=NWORLD, nconmax=8, njmax=32)
    mjw.reset_data_keyframe(mw, dw, 0)
    print(f"  import + put_model + make_data : {time.perf_counter() - t0:7.2f} s")
    print(f"  first mjw.step                 : {timed(lambda: mjw.step(mw, dw)):7.2f} s")
    print(f"  later mjw.step (Python launch) : {timed(lambda: mjw.step(mw, dw), 100, 5) * 1e3:7.3f} ms")
    with wp.ScopedCapture() as cap:
        mjw.step(mw, dw)
    print(f"  CUDA graph launch of one step  : {timed(lambda: wp.capture_launch(cap.graph), 100, 5) * 1e3:7.3f} ms")

    def cpu_controller():
        z = dw.qpos.numpy()[:, 2]                   # GPU -> CPU copy (waits for the GPU to finish)
        vz = dw.qvel.numpy()[:, 2]
        thrust = 2.2416 + 2.0 * (1.0 - z) - 1.0 * vz  # a PD altitude controller in NumPy, all worlds
        dw.ctrl.assign(np.repeat(thrust[:, None], 4, axis=1).astype(np.float32))  # CPU -> GPU copy

    def step_with_cpu_controller():
        cpu_controller()
        wp.capture_launch(cap.graph)
    print(f"  controller on the CPU alone    : {timed(cpu_controller, 100, 5) * 1e3:7.3f} ms")
    print(f"  graph step + CPU controller    : {timed(step_with_cpu_controller, 100, 5) * 1e3:7.3f} ms")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        child(sys.argv[2])
    else:
        print(f"model: {XML.name}, nworld = {NWORLD}")
        with tempfile.TemporaryDirectory() as cache:
            for label in ("run 1: empty kernel cache (cold)", "run 2: same cache again (warm)"):
                print(label)
                subprocess.run([sys.executable, __file__, "--child", cache], check=True)
