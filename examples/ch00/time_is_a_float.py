import mujoco

model = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")   # an empty world
data = mujoco.MjData(model)

for _ in range(500):                 # 500 steps of 0.002 s should be exactly 1 s...
    mujoco.mj_step(model, data)

print(repr(data.time))               # repr shows every digit
print(data.time == 1.0)              # ...but floating-point sums are not exact
print(abs(data.time - 1.0) < 1e-9)   # compare with a tolerance instead
