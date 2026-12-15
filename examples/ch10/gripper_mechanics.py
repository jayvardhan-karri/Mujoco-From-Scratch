"""How the Menagerie Panda gripper works: one actuator, a tendon and an equality constraint."""
import mujoco

from panda_utils import load_panda

model, data = load_panda()
act = model.actuator("actuator8")
print("actuator8 drives tendon:", model.tendon(act.trnid[0]).name)
print("  gain", act.gainprm[0].round(5), " bias", act.biasprm[:3], " ctrlrange", act.ctrlrange)
print("tendon 'split' = 0.5 * finger_joint1 + 0.5 * finger_joint2  (average opening per finger)")
eq = model.eq(0)
print("equality:", mujoco.mjtEq(eq.type[0]).name, "between",
      model.joint(eq.obj1id[0]).name, "and", model.joint(eq.obj2id[0]).name)

print("\nctrl  -> finger1  finger2  width   tendon force")
for ctrl in [255, 192, 128, 64, 0]:
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    data.ctrl[7] = ctrl
    for _ in range(1000):                         # 2 s: plenty of time to settle
        mujoco.mj_step(model, data)
    f1, f2 = data.qpos[7], data.qpos[8]
    print(f"{ctrl:4d}  -> {f1 * 1000:6.2f}  {f2 * 1000:6.2f}  {(f1 + f2) * 1000:6.2f} mm"
          f"  {data.actuator_force[7]:7.3f} N")
