from pathlib import Path

import mujoco

HERE = Path(__file__).parent

spec = mujoco.MjSpec.from_file(str(HERE / "pendulum.xml"))   # editable, not yet compiled

# A change that is NOT safe on a compiled MjModel: make the ball bigger, add a body
spec.geom("bob").size[0] = 0.15
extra = spec.worldbody.add_body(name="marker", pos=[0.5, 0, 0.2])
extra.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.05, 0, 0], rgba=[0, 1, 0, 1])

model = spec.compile()                    # new MjModel with the new sizes
print("nbody:", model.nbody, " bob radius:", model.geom("bob").size[0])

xml = spec.to_xml()                       # the edited model as MJCF text
start = xml.index('<body name="pole"')
print(xml[start:])
