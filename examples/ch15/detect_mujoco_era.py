"""Guess which MuJoCo era a repository was written for, from tell-tale strings.

Usage:  python detect_mujoco_era.py PATH_TO_REPO
Without an argument it scans two tiny demo 'repos' written to a temp folder.
"""
import re
import sys
import tempfile
from pathlib import Path

CLUES = [  # (regex, era, meaning)
    (r"import mujoco_py|from mujoco_py|mujoco-py|mujoco_py", "<=2.1 (mujoco-py)", "OpenAI mujoco-py bindings"),
    (r"mjkey\.txt|\.mujoco/mujoco2\d\d", "<=2.1 (mujoco-py)", "license key / ~/.mujoco install"),
    (r"import gym\b|gym==|gym\[mujoco\]", "old gym", "pre-Gymnasium RL API"),
    (r"from dm_control|dm_control", "dm_control", "DeepMind's control suite / mjcf library"),
    (r"\bimport mujoco\b", ">=2.1.2 (official bindings)", "official Python bindings"),
    (r"mujoco==2\.|mujoco>=2\.|mujoco<3", "2.x", "pinned to MuJoCo 2"),
    (r"mujoco==3\.|mujoco>=3\.|mujoco<4", "3.x", "pinned to MuJoCo 3"),
    (r"<composite\b", "<4.0", "composite element (removed in 4.0)"),
    (r"orthographic=", "<3.5", "camera orthographic attribute (renamed in 3.5)"),
    (r"\.qM\b", "<3.11", "data.qM (removed in 3.11)"),
    (r"MjSpec|mjspec", ">=3.2", "MjSpec model editing"),
    (r"mujoco_warp|mujoco-warp", ">=3.5", "MuJoCo Warp"),
    (r"mujoco-core|mujoco_studio|mujoco-studio", ">=4.0", "MuJoCo 4 packaging"),
]
SUFFIXES = {".py", ".txt", ".toml", ".cfg", ".xml", ".md", ".ipynb", ".yaml", ".yml"}


def scan(repo):
    found = {}
    for path in Path(repo).rglob("*"):
        if path.is_file() and path.suffix in SUFFIXES:
            text = path.read_text(errors="ignore")
            for pattern, era, meaning in CLUES:
                if re.search(pattern, text):
                    found.setdefault((era, meaning), set()).add(path.name)
    return found


def report(repo):
    print(f"== {Path(repo).name}")
    for (era, meaning), files in sorted(scan(repo).items()):
        print(f"  {era:28s} {meaning:42s} ({', '.join(sorted(files))})")


if len(sys.argv) > 1:
    report(sys.argv[1])
else:
    demo = {
        "old_repo/requirements.txt": "mujoco-py<2.2,>=2.1\ngym==0.21.0\n",
        "old_repo/train.py": "import gym\nimport mujoco_py\nsim = mujoco_py.MjSim(model)\n",
        "new_repo/pyproject.toml": 'dependencies = ["mujoco>=3.3", "gymnasium[mujoco]"]\n',
        "new_repo/env.py": "import mujoco\nspec = mujoco.MjSpec.from_file('robot.xml')\n",
        "new_repo/robot.xml": "<camera orthographic='true'/>\n",
    }
    with tempfile.TemporaryDirectory() as tmp:
        for name, text in demo.items():
            (Path(tmp) / name).parent.mkdir(parents=True, exist_ok=True)
            (Path(tmp) / name).write_text(text)
        for repo in ["old_repo", "new_repo"]:
            report(Path(tmp) / repo)
