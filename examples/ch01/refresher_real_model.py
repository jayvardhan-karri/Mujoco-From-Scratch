# The same ideas on a real MuJoCo model.
import mujoco

model = mujoco.MjModel.from_xml_string("""
<mujoco>
  <worldbody>
    <body name="ball" pos="0 0 1"><freejoint/><geom size="0.1"/></body>
  </worldbody>
</mujoco>""")

print(type(model))                     # MjModel is a class; model is an object of it
print(type(model.opt))                 # model.opt is another object (class MjOption)
print(model.opt.timestep)              # ...with attributes
model.opt.timestep = 0.001             # which you can change
print(model.opt.timestep)
print(model.nbody, model.nq)           # simple integer attributes
print(model.body("ball").name)         # body("ball") is a method call returning an object
print(mujoco.mj_versionString())       # a plain function in the mujoco module
