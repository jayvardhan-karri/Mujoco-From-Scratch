from pathlib import Path

import mujoco

HERE = Path(__file__).parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)                     # create the folder if it doesn't exist

model = mujoco.MjModel.from_xml_path(str(HERE / "pendulum.xml"))
data = mujoco.MjData(model)
data.qpos[0] = 0.5
mujoco.mj_forward(model, data)

mujoco.mj_printModel(model, str(OUT / "pendulum_model.txt"))
mujoco.mj_printData(model, data, str(OUT / "pendulum_data.txt"))

for name in ("pendulum_model.txt", "pendulum_data.txt"):
    lines = (OUT / name).read_text().splitlines()
    print(f"{name}: {len(lines)} lines")
