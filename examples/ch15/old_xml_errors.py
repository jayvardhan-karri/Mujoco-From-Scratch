"""Load typical MuJoCo 3.x XML under 4.1: the exact error messages, and the 4.x spelling."""
import mujoco

W = "<mujoco><worldbody>{}</worldbody>{}</mujoco>"
J = "<body><joint name='j'/><geom size='.1'/></body>"
CASES = [
    ("camera orthographic (renamed in 3.5)",
     W.format("<camera orthographic='true'/>", ""),
     W.format("<camera projection='orthographic'/>", "")),
    ("per-geom solmix (removed in 4.1)",
     W.format("<geom size='.1' solmix='0.5'/>", ""),
     "<mujoco><option solmix='average'/><worldbody><geom size='.1'/></worldbody></mujoco>"),
    ("composite cable (removed in 4.0)",
     W.format("<composite type='cable' count='10 1 1'/>", ""),
     W.format("<flexcomp name='rope' type='grid' dim='1' count='10 1 1' spacing='.05 1 1' "
              "radius='.01' mass='.1'><edge equality='true'/></flexcomp>", "")),
    ("dcmotor input='position' (redesigned in 3.12)",
     W.format(J, "<actuator><dcmotor joint='j' input='position' motorconst='.05' resistance='2'/></actuator>"),
     W.format(J, "<actuator><dcmotor joint='j' input='pos' motorconst='.05' resistance='2'/></actuator>")),
]

for label, old_xml, new_xml in CASES:
    print(label)
    try:
        mujoco.MjModel.from_xml_string(old_xml)
        print("  old -> still loads")
    except ValueError as e:
        print("  old ->", " | ".join(line for line in str(e).splitlines() if line))
    model = mujoco.MjModel.from_xml_string(new_xml)
    print(f"  new -> loads (nbody={model.nbody}, nu={model.nu})")

print("include the same file twice (error since 4.0)")
with mujoco.MjVfs() as vfs:
    vfs["part.xml"] = b"<mujoco><worldbody><geom size='.1'/></worldbody></mujoco>"
    vfs["main.xml"] = b"<mujoco><include file='part.xml'/><include file='./part.xml'/></mujoco>"
    try:
        mujoco.MjModel.from_xml_path("main.xml", vfs=vfs)
    except ValueError as e:
        print("  old ->", " | ".join(line for line in str(e).splitlines() if line))
