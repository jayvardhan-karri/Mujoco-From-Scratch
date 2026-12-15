"""The smallest MjSpec program: an empty world, compiled."""
import mujoco

spec = mujoco.MjSpec()        # an empty model description
print(type(spec.worldbody))   # the world body already exists

model = spec.compile()        # -> an ordinary MjModel
print("bodies:", model.nbody, " geoms:", model.ngeom)
print(spec.to_xml())
