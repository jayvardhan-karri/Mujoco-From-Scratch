"""MuJoCo 4.1: how solref of two touching geoms is combined (global option solmix)."""
import mujoco

XML = """
<mujoco>
  <option solmix="{solmix}"/>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1"/>                 <!-- default solref 0.02 1 -->
    <body name="box" pos="0 0 0.1">
      <freejoint/>
      <geom name="soft_box" type="box" size="0.1 0.1 0.1" solref="0.1 1"/>   <!-- a soft, rubbery box -->
    </body>
  </worldbody>
</mujoco>
"""
for solmix in ["average", "series"]:
    model = mujoco.MjModel.from_xml_string(XML.format(solmix=solmix))
    data = mujoco.MjData(model)
    for _ in range(1000):
        mujoco.mj_step(model, data)
    print(f"solmix={solmix:7s}: contact solref = {data.contact[0].solref},"
          f" box sinks {(0.1 - data.qpos[2]) * 1000:.3f} mm")
