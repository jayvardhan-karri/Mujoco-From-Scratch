"""The same row of boxes, built with MjSpec instead of strings."""
import mujoco

N = 5

spec = mujoco.MjSpec()
spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1])

for i in range(N):
    height = 0.05 + 0.05 * i
    spec.worldbody.add_geom(
        name=f"box{i}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.3 * i, 0, height],
        size=[0.1, 0.1, height],
    )

model = spec.compile()
print("geoms:", model.ngeom)
print("box2 size:", model.geom("box2").size)

# Need the XML too? MjSpec can write it for you.
print(spec.to_xml())
