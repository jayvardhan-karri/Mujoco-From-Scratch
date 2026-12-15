"""Three ways to ask 'which MuJoCo am I running?'"""
import mujoco

print("mujoco.__version__ :", mujoco.__version__)        # the Python package version
print("mj_versionString() :", mujoco.mj_versionString())  # the C library inside it
v = mujoco.mj_version()                                  # same, as one integer
print("mj_version()       :", v)
print("decoded            :", v // 1_000_000, (v // 1000) % 1000, v % 1000)
print("is 4.x or newer?   :", v >= 4_000_000)
