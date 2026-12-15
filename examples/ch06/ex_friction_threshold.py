"""Chapter 6 quiz solution: find the sliding angle of a box on a ramp by bisection."""
import mujoco
import numpy as np

XML = """
<mujoco>
  <option cone="elliptic"/>
  <worldbody>
    <geom type="box" size="1 0.5 0.05" euler="0 {angle} 0" friction="{mu} 0.005 0.0001"/>
    <body pos="{x} 0 {z}" euler="0 {angle} 0">
      <freejoint/>
      <geom type="box" size="0.05 0.05 0.05" mass="1" friction="{mu} 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>
"""


def slides(angle_deg, mu):
    a = np.radians(angle_deg)
    model = mujoco.MjModel.from_xml_string(
        XML.format(angle=angle_deg, mu=mu, x=0.1 * np.sin(a), z=0.1 * np.cos(a)))
    data = mujoco.MjData(model)
    start = data.qpos[:3].copy()
    for _ in range(500):
        mujoco.mj_step(model, data)
    return np.linalg.norm(data.qpos[:3] - start) > 0.01      # moved more than 1 cm in 1 s


for mu in [0.3, 0.5, 1.0]:
    low, high = 0.0, 60.0                                      # holds at low, slides at high
    while high - low > 0.05:
        mid = (low + high) / 2
        if slides(mid, mu):
            high = mid
        else:
            low = mid
    print(f"mu = {mu}: slides above {high:.2f} deg (theory atan(mu) = {np.degrees(np.arctan(mu)):.2f} deg)")
