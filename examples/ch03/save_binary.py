from pathlib import Path

import mujoco

HERE = Path(__file__).parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)

model = mujoco.MjModel.from_xml_path(str(HERE / "double_pendulum.xml"))
mujoco.mj_saveModel(model, str(OUT / "double_pendulum.mjb"))     # compiled, binary

loaded = mujoco.MjModel.from_binary_path(str(OUT / "double_pendulum.mjb"))
print("file size:", (OUT / "double_pendulum.mjb").stat().st_size, "bytes")
print("same sizes:", loaded.nq == model.nq and loaded.nbody == model.nbody,
      "| keyframes:", loaded.nkey)
