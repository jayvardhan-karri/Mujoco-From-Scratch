"""Degrees vs. radians, and Euler sequences (lesson 2.5)."""
import mujoco
import numpy as np

np.set_printoptions(precision=4, suppress=True)


def quat_of(body_attributes, compiler=""):
    """Compile a one-body model and return that body's quaternion."""
    xml = f"<mujoco>{compiler}<worldbody><body {body_attributes}/></worldbody></mujoco>"
    return mujoco.MjModel.from_xml_string(xml).body_quat[1]


print("Degrees vs. radians:")
print("  euler='0 90 0'                     ", quat_of('euler="0 90 0"'))
print("  euler='0 1.5708 0'                 ", quat_of('euler="0 1.5708 0"'))
print("  euler='0 1.5708 0', angle='radian' ",
      quat_of('euler="0 1.5708 0"', '<compiler angle="radian"/>'))

print("Same three angles, different sequences:")
for seq in ["xyz", "XYZ", "zyx"]:
    q = quat_of('euler="90 0 90"', f'<compiler eulerseq="{seq}"/>')
    print(f"  eulerseq='{seq}'  ", q)
