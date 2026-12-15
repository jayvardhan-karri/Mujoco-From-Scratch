"""Run typical MuJoCo 3.x Python code under 4.1 and show what breaks + the fix."""
import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_string(
    "<mujoco><worldbody><body><freejoint/><geom size='.1'/></body></worldbody></mujoco>")
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
M = np.zeros((model.nv, model.nv))
cam, scn = mujoco.MjvCamera(), mujoco.MjvScene(model, maxgeom=100)


def try_old(label, old, new):
    try:
        old()
        print(f"{label}: old code still works")
    except Exception as e:
        print(f"{label}:\n  old -> {type(e).__name__}: {str(e).splitlines()[0]}")
    print("  new ->", new())


try_old("1. data.qM (removed in 3.11)",
        lambda: data.qM,
        lambda: f"mj_fullM gives dense M, M[0,0] = {(mujoco.mj_fullM(model, data, M), M[0, 0])[1]:.3f}")
try_old("2. mj_fullM(m, dst, qM) (changed in 3.10)",
        lambda: mujoco.mj_fullM(model, M, data.M),
        lambda: "mujoco.mj_fullM(model, data, M) -> OK")
try_old("3. mjv_moveCamera(..., scn, cam) (changed in 3.11)",
        lambda: mujoco.mjv_moveCamera(model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0, 0.1, scn, cam),
        lambda: (mujoco.mjv_moveCamera(model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0, 0.1, cam),
                 f"distance now {cam.distance:.3f}")[1])


def unnamed_mesh():
    spec = mujoco.MjSpec()
    spec.add_mesh(file="box.obj")              # 3.x: mesh was silently named 'box'
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="box")
    with mujoco.MjVfs() as vfs:
        vfs["box.obj"] = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"
        return spec.compile(vfs)


def named_mesh():
    spec = mujoco.MjSpec()
    spec.add_mesh(name="box", file="box.obj")  # 4.x: always give assets a name
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="box")
    with mujoco.MjVfs() as vfs:
        vfs["box.obj"] = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"
        return f"compiled, nmesh = {spec.compile(vfs).nmesh}"


try_old("4. MjSpec.add_mesh(file=...) without a name (changed in 3.16)", unnamed_mesh, named_mesh)
