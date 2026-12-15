from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "double_pendulum.xml"))
data = mujoco.MjData(model)

print("number of keyframes:", model.nkey)
for k in range(model.nkey):
    mujoco.mj_resetDataKeyframe(model, data, k)      # reset data, then copy keyframe k in
    print(f"key {k} {model.key(k).name!r:13} qpos={data.qpos}  qvel={data.qvel}  ctrl={data.ctrl}")

# Usually you know the name, not the number:
key_id = model.key("horizontal").id
mujoco.mj_resetDataKeyframe(model, data, key_id)
mujoco.mj_step(model, data, 500)                     # simulate 0.5 s from that state
print(f"\n0.5 s after 'horizontal': qpos = {data.qpos.round(3)}")

mujoco.mj_resetDataKeyframe(model, data, key_id)     # ...and do exactly the same again
mujoco.mj_step(model, data, 500)
print(f"0.5 s after 'horizontal': qpos = {data.qpos.round(3)}   (identical: deterministic)")
