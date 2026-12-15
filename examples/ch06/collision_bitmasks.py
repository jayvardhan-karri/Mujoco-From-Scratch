"""contype/conaffinity: the rule, and MuJoCo agreeing with it."""
import mujoco

XML = """
<mujoco>
  <worldbody>
    <body pos="0 0 0"><freejoint/><geom type="sphere" size="0.1" contype="{t1}" conaffinity="{a1}"/></body>
    <body pos="0.15 0 0"><freejoint/><geom type="sphere" size="0.1" contype="{t2}" conaffinity="{a2}"/></body>
  </worldbody>
</mujoco>
"""


def rule(t1, a1, t2, a2):
    """Two geoms can collide if either one's contype shares a bit with the other's conaffinity."""
    return bool((t1 & a2) or (t2 & a1))


print("geom A (type,aff)  geom B (type,aff)   rule says   MuJoCo ncon")
cases = [((1, 1), (1, 1)), ((0, 0), (1, 1)), ((1, 0), (1, 0)), ((1, 0), (0, 1)),
         ((2, 2), (1, 1)), ((2, 2), (2, 2)), ((3, 3), (2, 2)), ((0, 1), (0, 1))]
for (t1, a1), (t2, a2) in cases:
    model = mujoco.MjModel.from_xml_string(XML.format(t1=t1, a1=a1, t2=t2, a2=a2))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)            # runs collision detection
    collide = "collide" if rule(t1, a1, t2, a2) else "ignore"
    print(f"      ({t1},{a1})              ({t2},{a2})          {collide:8s}       {data.ncon}")
