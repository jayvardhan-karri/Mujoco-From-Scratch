from pathlib import Path

import mujoco

HERE = Path(__file__).parent
(HERE / "output").mkdir(exist_ok=True)

pendulum = mujoco.MjModel.from_xml_path(str(HERE / "pendulum.xml"))
box = mujoco.MjModel.from_xml_path(str(HERE / "falling_box.xml"))   # now the "last" XML

mujoco.mj_saveLastXML(str(HERE / "output" / "pendulum_saved.xml"), pendulum)
