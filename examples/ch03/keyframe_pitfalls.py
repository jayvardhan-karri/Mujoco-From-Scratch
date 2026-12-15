import mujoco

ARM = """
<mujoco>
  <worldbody>
    <body name="upper" pos="0 0 1">
      <joint name="shoulder" axis="0 1 0" range="-90 90"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.03"/>
      <body name="lower" pos="0 0 -0.5">
        <joint name="elbow" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.03"/>
      </body>
    </body>
  </worldbody>
  <keyframe>
    {keys}
  </keyframe>
</mujoco>
"""

# Pitfall 1: degrees. The joint range is converted to radians, the keyframe is NOT.
model = mujoco.MjModel.from_xml_string(ARM.format(keys='<key name="up" qpos="90 0"/>'))
print("shoulder range (converted):", model.joint("shoulder").range.round(4))
print("key 'up' qpos (as written):", model.key("up").qpos)

# Pitfall 2: too few numbers -> the rest is silently taken from qpos0
model = mujoco.MjModel.from_xml_string(ARM.format(keys='<key name="short" qpos="1.0"/>'))
print("key 'short' qpos:", model.key("short").qpos)

# Pitfall 3: too many numbers -> compile error
try:
    mujoco.MjModel.from_xml_string(ARM.format(keys='<key name="long" qpos="1.0 0.5 0.2"/>'))
except ValueError as err:
    print("ValueError:", err)
