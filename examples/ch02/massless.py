"""Moving bodies need mass: what the compiler says, and when it doesn't mind (lesson 2.7)."""
import mujoco

CASES = {
    "joint, no geom":
        '<body name="ghost"><joint type="hinge"/></body>',
    "joint, geom with mass 0":
        '<body name="ghost"><joint type="hinge"/><geom size="0.1" mass="0"/></body>',
    "no joint, no geom (welded marker)":
        '<body name="marker" pos="0 0 1"/>',
    "massless body with a heavy child":
        '<body name="link"><joint type="hinge"/><body><geom size="0.1"/></body></body>',
}

for label, body in CASES.items():
    xml = f"<mujoco><worldbody>{body}</worldbody></mujoco>"
    try:
        mujoco.MjModel.from_xml_string(xml)
        print(f"--- {label}: OK")
    except ValueError as err:
        print(f"--- {label}: ERROR")
        print(str(err).strip())
