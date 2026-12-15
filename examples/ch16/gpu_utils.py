"""gpu_utils.py - a tiny toolbox for batched MuJoCo Warp scripts (lessons 16.5-16.8).

Every helper is explained in lesson 16.5. Other scripts in examples/ch16 use it with:
    import gpu_utils as gu
Importing this module also imports warp (quietly) and mujoco_warp as gu.mjw.
"""
import subprocess
import time
from pathlib import Path

import mujoco
import numpy as np
import warp as wp

wp.config.log_level = wp.LOG_WARNING      # must be set before mujoco_warp is imported
import mujoco_warp as mjw  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MENAGERIE = ROOT / "third_party" / "mujoco_menagerie"
QUAD_XML = HERE / "quadrotor_gpu.xml"          # lesson 16.4: the ch11 drone, GPU-friendly
IMG = ROOT / "site" / "img" / "ch16"
IMG.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- setting up a batch
def make_batch(mjm, nworld, nconmax=None, njmax=None, batch_fields=(), keyframe=None):
    """Model + data for `nworld` worlds on the GPU.

    batch_fields: model fields that get one row per world (for randomization),
                  e.g. ("body_mass", "actuator_gainprm"). All other fields are shared.
    keyframe:     index of a keyframe to put every world in (None = qpos0).
    """
    m = mjw.put_model(mjm, batch_sizes={name: nworld for name in batch_fields})
    d = mjw.make_data(mjm, nworld=nworld, nconmax=nconmax, njmax=njmax)
    if keyframe is not None:
        mjw.reset_data_keyframe(m, d, keyframe)
    return m, d


def set_worlds(m, d, qpos=None, qvel=None, mask=None):
    """Write qpos and/or qvel rows (NumPy, shape (nworld, nq) / (nworld, nv)) into the GPU data.

    mask: optional bool array (nworld,). Only worlds where mask is True are written,
          the others keep their state. Everything happens on the GPU (mjw.set_state).
    """
    parts, sig = [], 0
    if qpos is not None:
        parts.append(np.asarray(qpos, dtype=np.float32))
        sig |= mjw.State.QPOS
    if qvel is not None:
        parts.append(np.asarray(qvel, dtype=np.float32))
        sig |= mjw.State.QVEL
    state = wp.array(np.hstack(parts), dtype=float)
    active = None if mask is None else wp.array(np.asarray(mask, dtype=bool), dtype=bool)
    mjw.set_state(m, d, state, int(sig), active)


class Resetter:
    """Fast per-world reset: keyframe first, then your own qpos/qvel, for masked worlds only.

    Both operations are recorded once as a CUDA graph; each call only copies the mask
    and the new states to the GPU and replays the graph (well under a millisecond).
    """

    def __init__(self, m, d, key=0):
        n = d.nworld
        self.key_id = key
        self.key = wp.zeros(n, dtype=int)                   # per world: key_id, or -1 = keep
        self.mask = wp.zeros(n, dtype=bool)
        self.state = wp.zeros((n, m.nq + m.nv), dtype=float)
        self.nq = m.nq
        with wp.ScopedCapture() as cap:
            mjw.reset_data_keyframe(m, d, self.key)
            mjw.set_state(m, d, self.state, int(mjw.State.QPOS | mjw.State.QVEL), self.mask)
        self.graph = cap.graph

    def __call__(self, mask, qpos, qvel=None):
        mask = np.asarray(mask, dtype=bool)
        state = np.zeros(self.state.shape, dtype=np.float32)
        state[:, :self.nq] = qpos
        if qvel is not None:
            state[:, self.nq:] = qvel
        self.key.assign(np.where(mask, self.key_id, -1).astype(np.int32))
        self.mask.assign(mask)
        self.state.assign(state)
        wp.capture_launch(self.graph)


def capture(m, d, nsub=1):
    """Record `nsub` physics steps as one CUDA graph. Replay it with wp.capture_launch(graph).

    The graph remembers the GPU addresses of m's and d's arrays: change their *contents*
    freely (assign, set_state...), but never replace an array object after capturing.
    """
    with wp.ScopedCapture() as cap:
        for _ in range(nsub):
            mjw.step(m, d)
    return cap.graph


# ---------------------------------------------------------------- looking at a few worlds
def world_to_mjdata(mjm, d, world, mjd, qpos=None):
    """Copy one world's state into a CPU MjData (positions only) and run mj_forward.

    Pass `qpos` (an (nworld, nq) NumPy array you already downloaded) to avoid another copy.
    """
    q = d.qpos.numpy() if qpos is None else qpos
    mjd.qpos[:] = q[world]
    mujoco.mj_forward(mjm, mjd)
    return mjd


def render_worlds(mjm, qpos, worlds, renderer, mjd, camera=-1):
    """Render the given worlds (indices into qpos, a NumPy (nworld, nq) array) on the CPU."""
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False    # hide rangefinder rays
    frames = []
    for w in worlds:
        world_to_mjdata(mjm, None, w, mjd, qpos=qpos)
        renderer.update_scene(mjd, camera=camera, scene_option=opt)
        frames.append(renderer.render())
    return frames


def tile(frames, ncol):
    """Arrange equally sized images in a grid with ncol columns."""
    h, w, c = frames[0].shape
    nrow = -(-len(frames) // ncol)                    # ceiling division
    grid = np.zeros((nrow * h, ncol * w, c), dtype=frames[0].dtype)
    for i, f in enumerate(frames):
        r, k = divmod(i, ncol)
        grid[r * h:(r + 1) * h, k * w:(k + 1) * w] = f
    return grid


# ---------------------------------------------------------------- measuring
def gpu_mem_mb():
    """(MB used by this process's Warp memory pool, MB used on the whole GPU per nvidia-smi)."""
    pool = wp.get_mempool_used_mem_current("cuda:0") / 2**20
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        smi = float(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        smi = float("nan")
    return pool, smi


def timed(fn, repeat=1):
    """Run fn() `repeat` times and return the seconds per call (GPU work included)."""
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeat):
        fn()
    wp.synchronize()
    return (time.perf_counter() - t0) / repeat


def plot_style():
    """Common Matplotlib look for the chapter 16 figures (cosmetic only)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "axes.prop_cycle": plt.cycler(color=["#257de0", "#f47230", "#00b894", "#d28e05",
                                             "#e24d8b", "#008a17", "#6a4ce2", "#ec4647"]),
        "axes.grid": True, "grid.color": "#e7e7e7", "axes.edgecolor": "#c2c2c2",
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
        "lines.linewidth": 1.8, "legend.frameon": False, "legend.fontsize": 9,
        "figure.dpi": 110, "savefig.dpi": 110, "savefig.bbox": "tight",
    })
    return plt
