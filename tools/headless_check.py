"""Run an example script with the interactive viewer replaced by a fake.

Lets authors (and you) verify that viewer-based examples run without opening
a window. Usage, from the project root:

    .venv\\Scripts\\python.exe tools\\headless_check.py examples\\ch04\\passive_viewer.py [--syncs 300]

- mujoco.viewer.launch_passive returns a fake handle whose is_running() turns
  False after --syncs calls to sync().
- mujoco.viewer.launch / launch_from_path just load the model and step it.
- time.sleep is replaced by a no-op so real-time loops finish quickly.
"""
import argparse
import contextlib
import runpy
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer


class FakeHandle:
    def __init__(self, model, data, max_syncs):
        self.m, self.d = model, data
        self.cam = mujoco.MjvCamera()
        self.opt = mujoco.MjvOption()
        self.perturb = mujoco.MjvPerturb()
        self.viewport = None
        self.user_scn = mujoco.MjvScene(model, maxgeom=1000)
        self._left = max_syncs
        self._open = True

    def is_running(self):
        return self._open and self._left > 0

    def sync(self, state_only=False):
        self._left -= 1

    @contextlib.contextmanager
    def lock(self):
        yield

    def close(self):
        self._open = False

    # overlay / asset-update helpers of the real handle: accept and ignore
    def __getattr__(self, name):
        if name.startswith(("set_", "clear_", "update_")):
            return lambda *a, **k: None
        raise AttributeError(name)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("script")
    ap.add_argument("--syncs", type=int, default=300)
    ap.add_argument("args", nargs=argparse.REMAINDER)
    a = ap.parse_args()

    def fake_launch_passive(model, data, **kw):
        print(f"[headless] launch_passive(nq={model.nq}, nu={model.nu}) -> fake handle, {a.syncs} syncs")
        return FakeHandle(model, data, a.syncs)

    def fake_launch(model=None, data=None, **kw):
        if model is None:
            print("[headless] launch() with no model: nothing to check")
            return
        data = data if data is not None else mujoco.MjData(model)
        for _ in range(500):
            mujoco.mj_step(model, data)
        print(f"[headless] launch(): stepped 500 times, t={data.time:.3f}")

    def fake_launch_from_path(path):
        fake_launch(mujoco.MjModel.from_xml_path(str(path)))

    mujoco.viewer.launch_passive = fake_launch_passive
    mujoco.viewer.launch = fake_launch
    mujoco.viewer.launch_from_path = fake_launch_from_path
    time.sleep = lambda s: None

    script = Path(a.script).resolve()
    sys.argv = [str(script)] + a.args
    sys.path.insert(0, str(script.parent))
    runpy.run_path(str(script), run_name="__main__")
    print("[headless] finished OK")


if __name__ == "__main__":
    main()
