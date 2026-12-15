import time
from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "double_pendulum.xml"))
data = mujoco.MjData(model)
N = 200_000


def timeit(label, func):
    start = time.perf_counter()
    for _ in range(N):
        func()
    per_call = (time.perf_counter() - start) / N
    print(f"{label:38s} {per_call * 1e9:7.0f} ns per call")


# 1) Look the name up every time
timeit('data.joint("elbow").qpos[0]', lambda: data.joint("elbow").qpos[0])

# 2) Look up the address once, then index the big array
elbow_adr = model.jnt_qposadr[model.joint("elbow").id]
timeit("data.qpos[elbow_adr]", lambda: data.qpos[elbow_adr])

# 3) Keep the view object once, then read through it
elbow_qpos = data.joint("elbow").qpos
timeit("elbow_qpos[0]  (cached view)", lambda: elbow_qpos[0])

# For comparison: one whole physics step
timeit("mujoco.mj_step(model, data)", lambda: mujoco.mj_step(model, data))
