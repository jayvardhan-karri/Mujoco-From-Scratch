"""Five mistakes everybody makes with MjSpec, and the messages they produce."""
import mujoco


def attempt(label, build):
    spec = mujoco.MjSpec()
    try:
        build(spec)
        spec.compile()
        print(f"{label}: OK")
    except Exception as err:
        first_line = str(err).splitlines()[0]
        print(f"{label}:\n    {type(err).__name__}: {first_line}")


def no_size(spec):          # 1. forgot size -> it stays [0, 0, 0]
    spec.worldbody.add_body(pos=[0, 0, 1]).add_geom(type=mujoco.mjtGeom.mjGEOM_BOX)

def string_type(spec):      # 2. XML habit: type as a string
    spec.worldbody.add_geom(type="box", size=[0.1, 0.1, 0.1])

def no_trntype(spec):       # 3. actuator with a target but no transmission type
    body = spec.worldbody.add_body()
    body.add_joint(name="hinge")
    body.add_geom(size=[0.1, 0, 0])
    spec.add_actuator(name="motor", target="hinge")

def typo_target(spec):      # 4. target name does not exist
    body = spec.worldbody.add_body()
    body.add_joint(name="hinge")
    body.add_geom(size=[0.1, 0, 0])
    spec.add_actuator(target="hindge", trntype=mujoco.mjtTrn.mjTRN_JOINT)

def duplicate_name(spec):   # 5. two bodies with the same name
    spec.worldbody.add_body(name="link")
    spec.worldbody.add_body(name="link")


for label, build in [("1 no size", no_size), ("2 string type", string_type),
                     ("3 no trntype", no_trntype), ("4 typo in target", typo_target),
                     ("5 duplicate name", duplicate_name)]:
    attempt(label, build)
