"""Attributes deprecated in late 3.x still load in 4.1, but MuJoCo prints a warning."""
import sys

import mujoco

sys.stdout.reconfigure(line_buffering=True)  # keep Python prints in order with MuJoCo's C output
BODY = "<worldbody><body><freejoint/><geom size='.1'/></body></worldbody>"

print("1) <compiler settotalmass='2'/>")
model = mujoco.MjModel.from_xml_string(f"<mujoco><compiler settotalmass='2'/>{BODY}</mujoco>")
print("   total mass:", round(model.body_subtreemass[0], 3))

print("2) <statistic meaninertia='1'/>")
mujoco.MjModel.from_xml_string(f"<mujoco><statistic meaninertia='1'/>{BODY}</mujoco>")

print("3) the 4.x way: scale masses after compiling")
model = mujoco.MjModel.from_xml_string(f"<mujoco>{BODY}</mujoco>")
mujoco.mj_setTotalmass(model, 2.0)            # rescales body_mass and inertias
mujoco.mj_setConst(model, mujoco.MjData(model))  # recomputes derived constants (subtree masses...)
print("   total mass:", round(model.body_subtreemass[0], 3))
