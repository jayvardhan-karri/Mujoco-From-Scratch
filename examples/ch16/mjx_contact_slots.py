"""Lesson 16.2: MJX (JAX) reserves a contact slot for every candidate pair, touching or not.

JAX needs fixed array shapes, so mjx.make_data sizes the contact and constraint arrays from the
model alone, and every step runs the collision function on every candidate pair.
"""
from pathlib import Path

import mujoco
from mujoco import mjx

ROOT = Path(__file__).resolve().parents[2]
MENAGERIE = ROOT / "third_party" / "mujoco_menagerie"
MODELS = [ROOT / "examples/ch11/quadrotor.xml", ROOT / "examples/ch16/quadrotor_gpu.xml",
          MENAGERIE / "unitree_go2/scene_mjx.xml", MENAGERIE / "unitree_g1/scene_mjx.xml",
          MENAGERIE / "franka_emika_panda/mjx_scene.xml"]

print(f"{'model':32s} {'contact slots':>13s} {'constraint rows':>16s}")
for path in MODELS:
    m = mujoco.MjModel.from_xml_path(str(path))
    d = mjx.make_data(m)                         # JAX implementation (the default on this machine)
    name = f"{path.parent.name}/{path.name}"
    print(f"{name:32s} {d._impl.contact.dist.shape[0]:13d} {d._impl.efc_J.shape[0]:16d}")
