"""Box on a ramp: does it slide? Compare with the textbook threshold tan(angle) = mu."""
import mujoco
import numpy as np

XML = """
<mujoco>
  <option fricmix="{fricmix}" cone="{cone}"/>
  <worldbody>
    <geom name="ramp" type="box" size="1 0.5 0.05" euler="0 {angle} 0" friction="{mu_ramp} 0.005 0.0001"/>
    <body name="box" pos="{x} 0 {z}" euler="0 {angle} 0">
      <freejoint/>
      <geom type="box" size="0.05 0.05 0.05" mass="1" friction="{mu_box} 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>
"""


def slide_distance(angle_deg, mu_ramp, mu_box, fricmix="max", cone="pyramidal"):
    a = np.radians(angle_deg)
    x, z = 0.1 * np.sin(a), 0.1 * np.cos(a)           # box resting on the tilted ramp surface
    model = mujoco.MjModel.from_xml_string(XML.format(angle=angle_deg, x=x, z=z, mu_ramp=mu_ramp,
                                                      mu_box=mu_box, fricmix=fricmix, cone=cone))
    data = mujoco.MjData(model)
    start = data.qpos[:3].copy()
    for _ in range(500):                                # 1 s
        mujoco.mj_step(model, data)
    return np.linalg.norm(data.qpos[:3] - start) * 1000  # millimetres


def verdict(mm):
    return f"{mm:7.2f} mm {'SLIDES' if mm > 10 else 'holds '}"


print(f"Part 1: mu = 0.5 on both geoms, threshold atan(0.5) = {np.degrees(np.arctan(0.5)):.2f} deg")
print("  angle    cone=pyramidal (default)   cone=elliptic")
for angle in [20, 24, 26, 26.5, 27, 28, 32]:
    print(f"  {angle:4.1f}     {verdict(slide_distance(angle, 0.5, 0.5))}"
          f"          {verdict(slide_distance(angle, 0.5, 0.5, cone='elliptic'))}")

print("\nPart 2: ramp mu = 0.8, box mu = 0.2 -- how are they combined? (elliptic cones)")
for rule, mu in [("max", 0.8), ("geometric", np.sqrt(0.8 * 0.2)), ("min", 0.2)]:
    results = [verdict(slide_distance(a, 0.8, 0.2, fricmix=rule, cone="elliptic")) for a in (15, 30)]
    print(f"  fricmix={rule:9s} -> mu = {mu:.2f}, threshold {np.degrees(np.arctan(mu)):4.1f} deg:"
          f"  15 deg {results[0]},  30 deg {results[1]}")
