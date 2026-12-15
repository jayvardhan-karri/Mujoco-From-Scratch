# A small script to practise debugging in VS Code: set a breakpoint on the marked line.
import mujoco

XML = """
<mujoco>
  <worldbody>
    <geom type="plane" size="1 1 0.1"/>
    <body name="ball" pos="0 0 0.5">
      <freejoint/>
      <geom type="sphere" size="0.05"/>
    </body>
  </worldbody>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)

for step in range(500):
    mujoco.mj_step(model, data)
    if step % 100 == 0:
        height = data.qpos[2]          # <-- put a breakpoint on this line
        print(f"step {step:3d}  t = {data.time:.3f} s  z = {height:.4f} m")
