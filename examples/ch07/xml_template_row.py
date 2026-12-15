"""Build a row of boxes by gluing XML strings together (the "template" way)."""
import mujoco

N = 5  # how many boxes we want

box_lines = []
for i in range(N):
    x = 0.3 * i
    height = 0.05 + 0.05 * i
    box_lines.append(
        f'<geom name="box{i}" type="box" pos="{x} 0 {height}" size="0.1 0.1 {height}"/>'
    )

XML = f"""
<mujoco>
  <worldbody>
    <geom type="plane" size="2 2 0.1"/>
    {chr(10).join(box_lines)}
  </worldbody>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(XML)
print("geoms:", model.ngeom)
print(box_lines[2])
