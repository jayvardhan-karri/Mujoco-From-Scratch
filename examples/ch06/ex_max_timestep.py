"""Chapter 6 quiz solution: the largest timestep that keeps a stiff spring stable, per integrator."""
import mujoco

mujoco.set_mju_user_warning(lambda message: None)   # silence printed warnings; we check data.warning

XML = """
<mujoco>
  <option timestep="{dt}" integrator="{integrator}"/>
  <worldbody>
    <body>
      <joint type="slide" axis="1 0 0" stiffness="4000" damping="{damping}"/>
      <geom type="sphere" size="0.05" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""


def stable(dt, integrator, damping):
    model = mujoco.MjModel.from_xml_string(XML.format(dt=dt, integrator=integrator, damping=damping))
    data = mujoco.MjData(model)
    data.qpos[0] = 0.1
    for _ in range(round(3.0 / dt)):                           # 3 s, counted in steps
        mujoco.mj_step(model, data)
        if abs(data.qpos[0]) > 1.0 or data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
            return False
    return True


for damping in [0, 200]:
    for integrator in ["Euler", "implicitfast", "RK4"]:
        dts = [dt / 1000 for dt in range(1, 101)]                # 1 ms ... 100 ms
        largest = max((dt for dt in dts if stable(dt, integrator, damping)), default=None)
        print(f"damping {damping:3d}, {integrator:12s}: largest stable timestep {largest * 1000:5.0f} ms")
