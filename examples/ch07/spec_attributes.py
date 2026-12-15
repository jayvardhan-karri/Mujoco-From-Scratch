"""add_* returns an element object; you can read and change its attributes later."""
import mujoco

spec = mujoco.MjSpec()
body = spec.worldbody.add_body(name="block")
geom = body.add_geom(name="shape")      # no type/size given yet

print("defaults: type =", geom.type, " size =", geom.size, " rgba =", geom.rgba)

# Change attributes after creation, one by one
geom.type = mujoco.mjtGeom.mjGEOM_BOX
geom.size = [0.2, 0.1, 0.05]
geom.rgba = [0.2, 0.6, 1.0, 1.0]
body.pos = [0, 0, 0.5]
body.pos[2] += 0.25               # in-place edits on the arrays work too

joint = body.add_joint()          # default joint type is a hinge
joint.name = "slider"
joint.type = mujoco.mjtJoint.mjJNT_SLIDE
joint.axis = [1, 0, 0]

print("now:      type =", geom.type, " size =", geom.size, " pos =", body.pos)
print("joint:", joint.name, joint.type, "parent body:", joint.parent.name)

# Enums are integers with names
print(int(mujoco.mjtGeom.mjGEOM_BOX), mujoco.mjtGeom(6))

model = spec.compile()
print("compiled geom size:", model.geom("shape").size, " body pos:", model.body("block").pos)
