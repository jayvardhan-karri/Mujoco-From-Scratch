"""Trigger the most common MuJoCo errors on purpose and print the real messages.

Every case catches its exception, so the script exits normally (exit code 0).
"""
import sys

import mujoco
import numpy as np

sys.stdout.reconfigure(line_buffering=True)  # keep our prints in order with MuJoCo's C warnings


def show(title, fn):
    print(f"--- {title}")
    try:
        fn()
        print("(no error)")
    except Exception as e:
        lines = [line for line in str(e).splitlines() if line.strip()]
        print(f"{type(e).__name__}: " + "\n    ".join(lines[:3]))


OK = "<mujoco><worldbody><body name='b'><freejoint/><geom size='.1'/></body></worldbody></mujoco>"
model = mujoco.MjModel.from_xml_string(OK)
data = mujoco.MjData(model)

show("1. malformed XML (missing closing tag)",
     lambda: mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom size='.1'></worldbody></mujoco>"))
show("2. misspelled attribute",
     lambda: mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom szie='.1'/></worldbody></mujoco>"))
show("3. misspelled element",
     lambda: mujoco.MjModel.from_xml_string("<mujoco><worldbody><gemo size='.1'/></worldbody></mujoco>"))
show("4. moving body without mass",
     lambda: mujoco.MjModel.from_xml_string(
         "<mujoco><worldbody><body><joint/><site/></body></worldbody></mujoco>"))
show("5. free joint not at the top level",
     lambda: mujoco.MjModel.from_xml_string(
         "<mujoco><worldbody><body><body><freejoint/><geom size='.1'/></body></body></worldbody></mujoco>"))
show("6. file not found", lambda: mujoco.MjModel.from_xml_path("no_such_model.xml"))
show("7. mesh file not found",
     lambda: mujoco.MjModel.from_xml_string(
         "<mujoco><asset><mesh file='missing.stl'/></asset><worldbody/></mujoco>"))
show("8. wrong name in named access", lambda: data.body("robot"))
show("9. wrong-sized array (qpos has 7 numbers here)", lambda: data.qpos.__setitem__(slice(None), [0, 0, 1]))
show("10. Renderer bigger than the offscreen buffer", lambda: mujoco.Renderer(model, 1080, 1920))
show("11. forgot `import mujoco.viewer`", lambda: mujoco.viewer)


def jpg_texture():
    with mujoco.MjVfs() as vfs:
        vfs["wood.jpg"] = b"\xff\xd8\xff\xe0 (pretend JPEG bytes)"
        mujoco.MjModel.from_xml_string(
            "<mujoco><asset><texture name='wood' type='2d' file='wood.jpg'/></asset><worldbody/></mujoco>", vfs=vfs)


show("12. JPEG texture (only PNG and KTX are supported)", jpg_texture)


def explode():
    xml = """<mujoco><option timestep="0.05"/><worldbody><body><joint type="slide" stiffness="1e7"/>
             <geom size=".1" mass=".01"/></body></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    d.qpos[0] = 0.1
    resets, last_t = 0, 0.0
    for _ in range(100):
        mujoco.mj_step(m, d)
        if d.time < last_t:        # time jumped backwards: MuJoCo reset the data
            resets += 1
        last_t = d.time
    print(f"100 steps done, but time is only {d.time:.2f} s: MuJoCo reset the simulation {resets} times")


show("13. unstable simulation (very stiff spring, big timestep)", explode)
