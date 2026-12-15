"""Check which Menagerie robots you have, and print their size and license."""
from pathlib import Path

import mujoco

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"

ROBOTS = {  # folder -> scene file to load
    "franka_emika_panda": "scene.xml", "franka_fr3": "scene.xml",
    "universal_robots_ur5e": "scene.xml", "kinova_gen3": "scene.xml",
    "kuka_iiwa_14": "scene.xml", "robotiq_2f85": "scene.xml",
    "shadow_hand": "scene_right.xml", "unitree_go2": "scene.xml",
    "unitree_g1": "scene.xml", "boston_dynamics_spot": "scene.xml",
    "skydio_x2": "scene.xml", "bitcraze_crazyflie_2": "scene.xml",
    "aloha": "scene.xml",
}


def license_name(folder):
    """Very small license detector: look at the first lines of LICENSE."""
    text = (folder / "LICENSE").read_text(encoding="utf-8", errors="ignore")[:1500]
    if "Apache License" in text:
        return "Apache-2.0"
    if "MIT License" in text or "Permission is hereby granted" in text:
        return "MIT"
    if "Neither the name" in text:  # the clause that BSD-3 adds to BSD-2
        return "BSD-3-Clause"
    if "Redistribution and use" in text:
        return "BSD-2-Clause"
    return "see LICENSE"


print(f"{'folder':24s} {'nq':>3s} {'nv':>3s} {'nu':>3s}  license")
for name, scene in ROBOTS.items():
    folder = MENAGERIE / name
    if not folder.is_dir():
        print(f"{name:24s} MISSING - update your clone (git pull)")
        continue
    model = mujoco.MjModel.from_xml_path(str(folder / scene))
    xmls = ", ".join(sorted(p.name for p in folder.glob("*.xml")))
    print(f"{name:24s} {model.nq:3d} {model.nv:3d} {model.nu:3d}  "
          f"{license_name(folder)}")
    print(f"    files: {xmls}")
