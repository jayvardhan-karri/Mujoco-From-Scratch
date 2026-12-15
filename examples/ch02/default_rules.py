"""Which default class does each geom get? (lesson 2.11)"""
import mujoco

XML = """
<mujoco>
  <default>
    <geom rgba="0 1 0 1"/>                                  <!-- main: green -->
    <default class="red">
      <geom rgba="1 0 0 1" size="0.2 0.2 0.2"/>
      <default class="red_box">
        <geom type="box"/>                                  <!-- inherits red + size -->
      </default>
    </default>
  </default>
  <worldbody>
    <geom name="g1" size="0.1"/>                            <!-- no class: main -->
    <geom name="g2" class="red"/>                           <!-- explicit class -->
    <geom name="g3" class="red_box"/>
    <geom name="g4" class="red_box" rgba="0 0 1 1"/>        <!-- attribute beats class -->
    <body childclass="red_box">
      <geom name="g5"/>                                     <!-- from childclass -->
      <geom name="g6" class="main" size="0.05"/>            <!-- explicit class beats childclass -->
      <body>
        <geom name="g7"/>                                   <!-- childclass reaches grandchildren -->
      </body>
    </body>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
for i in range(model.ngeom):
    kind = mujoco.mjtGeom(model.geom_type[i]).name.replace("mjGEOM_", "").lower()
    print(f"{model.geom(i).name}: {kind:6s} size={model.geom_size[i]} rgba={model.geom_rgba[i]}")
