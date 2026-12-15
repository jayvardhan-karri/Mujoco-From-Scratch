"""The rules of attaching: prefixes, attaching twice, and what happens to the child."""
import mujoco
from parts import make_arm, make_gripper


def try_it(label, action):
    try:
        action()
        print(f"{label}: OK")
    except ValueError as err:
        print(f"{label}: {str(err).splitlines()[0]}")


# 1. Without a prefix, attached names get a leading "/"
arm = make_arm()
arm.attach(make_gripper(), site=arm.site("wrist"))
print("no prefix ->", [body.name for body in arm.bodies][-3:])

# 2. By default the child is MOVED into the parent, not copied ...
arm = make_arm()
gripper = make_gripper()
arm.attach(gripper, prefix="left/", site=arm.site("wrist"))
try_it("attach the same spec again", lambda: arm.attach(gripper, prefix="right/", site=arm.site("wrist")))
try_it("compile the child alone", gripper.compile)

# 3. ... unless the PARENT asks for copies
arm = make_arm()
arm.copy_during_attach = True
gripper = make_gripper()
arm.attach(gripper, prefix="a/", site=arm.site("wrist"))
arm.attach(gripper, prefix="b/", site=arm.site("wrist"))   # two grippers, one wrist (silly but legal)
try_it("compile parent with two copies", arm.compile)
try_it("compile the child alone", gripper.compile)

# 4. Two different children with the same prefix -> name clash
arm = make_arm()
arm.attach(make_gripper(), prefix="g/", site=arm.site("wrist"))
try_it("same prefix twice", lambda: arm.attach(make_gripper(), prefix="g/", site=arm.site("wrist")))
