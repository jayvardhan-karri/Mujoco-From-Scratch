# check_site: skip   (GPU benchmark, 1-3 minutes; run it with tools/run_heavy.py)
"""Lesson 16.7: GPU memory and speed versus nworld - how many worlds fit in 4 GB?

For the GPU quadrotor (lesson 16.4), Menagerie's Go2 scene_mjx.xml and the full Go2 scene.xml,
and nworld = 256 ... 4096 (the full Go2 only up to 2048: it is the memory-hungry one):
  - GPU memory of model + data, from Warp's memory pool (exact, this process only)
  - the biggest arrays in Data (what the memory is spent on)
  - steps per second with a CUDA graph
Then the Go2 at 2048 worlds with three njmax values. Saves site/img/ch16/memory_vs_nworld.png.
"""
import dataclasses
import gc
import subprocess

import mujoco
import numpy as np
import warp as wp

import gpu_utils as gu
mjw = gu.mjw

MODELS = {"quadrotor_gpu": (gu.QUAD_XML, 8, 32, 4096),                     # path, nconmax, njmax, max nworld
          "Go2 scene_mjx": (gu.MENAGERIE / "unitree_go2" / "scene_mjx.xml", 32, 192, 4096),
          "Go2 scene (full)": (gu.MENAGERIE / "unitree_go2" / "scene.xml", 32, 192, 2048)}
NWORLDS = [256, 512, 1024, 2048, 4096]


def array_bytes(obj, prefix=""):
    """{field name: bytes} for every Warp array inside a (nested) mjw dataclass."""
    out = {}
    for f in dataclasses.fields(obj):
        v = getattr(obj, f.name, None)
        if isinstance(v, wp.array):
            out[prefix + f.name] = v.capacity
        elif dataclasses.is_dataclass(v):
            out.update(array_bytes(v, prefix + f.name + "."))
    return out


def measure(mjm, nworld, nconmax, njmax):
    gc.collect()
    wp.synchronize()
    before = wp.get_mempool_used_mem_current("cuda:0")
    m = mjw.put_model(mjm)
    m.opt.warn_overflow = 0
    d = mjw.make_data(mjm, nworld=nworld, nconmax=nconmax, njmax=njmax)
    mjw.reset_data_keyframe(m, d, 0)
    graph = gu.capture(m, d, nsub=10)
    for _ in range(3):
        wp.capture_launch(graph)                          # warm-up
    sec = gu.timed(lambda: wp.capture_launch(graph), repeat=20)
    used = (wp.get_mempool_used_mem_current("cuda:0") - before) / 2**20
    sizes = array_bytes(d)
    del m, d, graph
    return used, nworld * 10 / sec, sizes


def smi_used_mb():
    """Memory used on the whole GPU (all processes), from nvidia-smi - does not start CUDA here."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return float(out.split()[0])


results = {}
smi_start = smi_used_mb()                         # before this process has touched the GPU
print(f"GPU memory in use before we start (all processes, nvidia-smi): {smi_start:.0f} MB of 4096 MB")
overhead = None
for name, (path, nconmax, njmax, max_nworld) in MODELS.items():
    mjm = mujoco.MjModel.from_xml_path(str(path))
    print(f"\n{name}: nv={mjm.nv}, nconmax={nconmax}, njmax={njmax}")
    results[name] = []
    for nworld in [n for n in NWORLDS if n <= max_nworld]:
        used, sps, sizes = measure(mjm, nworld, nconmax, njmax)
        results[name].append((nworld, used, sps))
        if overhead is None:                      # CUDA context + loaded kernels, not counted by Warp's pool
            overhead = smi_used_mb() - smi_start - used
            print(f"  (this process's fixed overhead, CUDA context + kernels: about {overhead:.0f} MB)")
        print(f"  nworld {nworld:5d}: {used:7.1f} MB = {used * 2**20 / nworld / 1024:5.1f} KB per world, "
              f"{sps / 1e6:5.2f} M steps/s   (nvidia-smi total now {smi_used_mb():.0f} MB)")
    top = sorted(sizes.items(), key=lambda kv: -kv[1])[:5]
    print(f"  biggest Data arrays at {nworld} worlds:",
          ", ".join(f"{k} {v / 2**20:.0f} MB" for k, v in top))
    n, mb = np.array(results[name])[-2:, :2].T                     # straight line through the last two points
    per_world, fixed = (mb[1] - mb[0]) / (n[1] - n[0]), mb[0] - (mb[1] - mb[0]) / (n[1] - n[0]) * n[0]
    free = 4096 - smi_start - overhead
    print(f"  -> {per_world * 1024:.1f} KB per world + {fixed:.0f} MB per model; the {free:.0f} MB that were free "
          f"would hold about {(free - fixed) / per_world:,.0f} worlds")

mjm = mujoco.MjModel.from_xml_path(str(MODELS["Go2 scene_mjx"][0]))   # the GPU-friendly Go2
print("\nGo2 scene_mjx, 2048 worlds, nconmax=32:")
for njmax in (64, 192, 384):
    used, sps, _ = measure(mjm, 2048, 32, njmax)
    print(f"  njmax {njmax:3d}: {used:6.1f} MB, {sps / 1e6:4.2f} M steps/s")

plt = gu.plot_style()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
for name, rows in results.items():
    n, mb, sps = np.array(rows).T
    ax1.plot(n, mb, "o-", label=name)
    ax2.plot(n, sps / 1e6, "o-", label=name)
ax1.axhline(4096 - smi_start - overhead, color="#666666", ls="--", lw=1)
ax1.text(270, (4096 - smi_start - overhead) * 0.6, "free GPU memory when the script started",
         color="#666666", fontsize=8)
ax1.set_yscale("log")
ax1.set_ylim(1, 4096)
ax1.set_xlabel("nworld")
ax1.set_ylabel("GPU memory for model + data [MB]")
ax2.set_xlabel("nworld")
ax2.set_ylabel("million steps per second")
for ax in (ax1, ax2):
    ax.set_xscale("log", base=2)
    ax.set_xticks(NWORLDS, [str(n) for n in NWORLDS])
    ax.legend()
fig.tight_layout()
fig.savefig(gu.IMG / "memory_vs_nworld.png")
print("saved", gu.IMG / "memory_vs_nworld.png")
