"""A stiff, heavily damped servo on a light link: Euler explodes, implicitfast doesn't."""
import mujoco

XML = """
<mujoco>
  <option timestep="0.002" integrator="{integrator}"/>
  <worldbody>
    <body name="finger">
      <joint name="j" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0.05 0 0" size="0.01" mass="0.02"/>
    </body>
  </worldbody>
  <actuator>
    <position joint="j" kp="5" kv="{kv}"/>
  </actuator>
</mujoco>
"""
print("kv     Euler                  implicitfast")
for kv in [0.001, 0.01, 0.05]:
    row = []
    for integrator in ["Euler", "implicitfast"]:
        model = mujoco.MjModel.from_xml_string(XML.format(integrator=integrator, kv=kv))
        data = mujoco.MjData(model)
        data.ctrl[0] = 0.5
        for _ in range(500):                                  # 1 s
            mujoco.mj_step(model, data)
            if data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
                break                                         # it blew up: stop
        bad = data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
        row.append("EXPLODED (reset)" if bad else f"angle {data.qpos[0]:.3f} rad")
    print(f"{kv:<6} {row[0]:22s} {row[1]}")
