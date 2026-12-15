"""Every line of the Python API cheat sheet (appendix A.2), executed in one go.

Each '# ---' section matches a table/snippet in the appendix. Run it to check your install.
"""
import tempfile
from pathlib import Path

import mujoco
import numpy as np

XML = """
<mujoco model="cheat">
  <worldbody>
    <light pos="0 0 3"/>
    <geom name="floor" type="plane" size="2 2 .1"/>
    <camera name="side" pos="0 -2 1" xyaxes="1 0 0 0 .45 .9"/>
    <body name="arm" pos="0 0 1">
      <joint name="hinge" type="hinge" axis="0 1 0"/>
      <geom name="link" type="capsule" fromto="0 0 0 .5 0 0" size=".04"/>
      <site name="tip" pos=".5 0 0"/>
    </body>
    <body name="ball" pos="1 0 .3"><freejoint/><geom name="ball" size=".1"/></body>
  </worldbody>
  <actuator><position name="servo" joint="hinge" kp="50"/></actuator>
  <sensor><framepos name="tip_pos" objtype="site" objname="tip"/></sensor>
  <keyframe><key name="up" qpos="-1.2  1 0 .3 1 0 0 0"/></keyframe>
</mujoco>
"""
# --- loading
model = mujoco.MjModel.from_xml_string(XML)
path = Path(tempfile.mkdtemp()) / "cheat.xml"
path.write_text(XML)
model = mujoco.MjModel.from_xml_path(str(path))
data = mujoco.MjData(model)
mujoco.mj_saveLastXML(str(path.with_name("saved.xml")), model)
print("sizes nq nv nu nbody nsensor:", model.nq, model.nv, model.nu, model.nbody, model.nsensor)

# --- stepping and resetting
mujoco.mj_step(model, data)                 # one step
mujoco.mj_step(model, data, nstep=10)       # ten steps
mujoco.mj_forward(model, data)              # recompute everything, time does not advance
mujoco.mj_resetData(model, data)            # back to qpos0, time 0
mujoco.mj_resetDataKeyframe(model, data, model.key("up").id)
mujoco.mj_forward(model, data)
print("time", data.time, "qpos", data.qpos.round(2))

# --- named access
print("body id", model.body("arm").id, "| name of body 1:", mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, 1))
print("hinge qpos", data.joint("hinge").qpos, "| qposadr", model.jnt_qposadr[model.joint("hinge").id])
data.actuator("servo").ctrl = 0.3
print("sensor tip_pos", data.sensor("tip_pos").data.round(3), "| geom rgba", model.geom("ball").rgba)

# --- frames (world coordinates, valid after mj_forward / mj_step)
print("xpos", data.body("arm").xpos, "| xquat", data.body("arm").xquat.round(3))
print("xmat 3x3 row0", data.body("arm").xmat.reshape(3, 3)[0].round(3), "| site", data.site("tip").xpos.round(3))

# --- state snapshot (copy!) and full physics state
saved_qpos = data.qpos.copy()
sig = mujoco.mjtState.mjSTATE_FULLPHYSICS
state = np.empty(mujoco.mj_stateSize(model, sig))
mujoco.mj_getState(model, data, state, sig)
mujoco.mj_setState(model, data, state, sig)

# --- Jacobians, mass matrix, inverse dynamics
jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
mujoco.mj_jacSite(model, data, jacp, jacr, model.site("tip").id)
M = np.zeros((model.nv, model.nv))
mujoco.mj_fullM(model, data, M)
mujoco.mj_inverse(model, data)
print("jacp[:,hinge]", jacp[:, 0].round(3), "| M[0,0]", M[0, 0].round(4), "| qfrc_bias[0]", data.qfrc_bias[0].round(3))

# --- contacts
mujoco.mj_resetData(model, data)
mujoco.mj_step(model, data, nstep=300)       # let the ball land
f6 = np.zeros(6)
for i in range(data.ncon):
    c = data.contact[i]
    mujoco.mj_contactForce(model, data, i, f6)
    print("contact", model.geom(c.geom1).name, "-", model.geom(c.geom2).name,
          "dist", round(c.dist, 4), "normal force", f6[0].round(2))

# --- ray casting
geomid = np.zeros(1, dtype=np.int32)
dist = mujoco.mj_ray(model, data, np.array([1.0, 0, 2]), np.array([0, 0, -1.0]), None, True, -1, geomid)
print("ray hit", model.geom(geomid[0]).name, "at distance", round(dist, 3))

# --- rotations (quaternions are [w, x, y, z])
q = np.zeros(4)
mujoco.mju_euler2Quat(q, np.radians([0, 0, 90]), "xyz")
R = np.zeros(9)
mujoco.mju_quat2Mat(R, q)
v = np.zeros(3)
mujoco.mju_rotVecQuat(v, np.array([1.0, 0, 0]), q)
q2 = np.zeros(4)
mujoco.mju_axisAngle2Quat(q2, np.array([0, 0, 1.0]), np.pi / 2)
qq = np.zeros(4)
mujoco.mju_mulQuat(qq, q, q2)
err = np.zeros(3)
mujoco.mju_subQuat(err, qq, q)
print("q", q.round(4), "| x-axis ->", v.round(3), "| q*q2", qq.round(3), "| subQuat", err.round(3))

# --- offscreen rendering
with mujoco.Renderer(model, height=240, width=320) as renderer:
    renderer.update_scene(data, camera="side")
    rgb = renderer.render()
    renderer.enable_depth_rendering()
    depth = renderer.render()
    renderer.disable_depth_rendering()
print("rgb", rgb.shape, rgb.dtype, "| depth", depth.shape, depth.dtype, "min", depth.min().round(2))

# --- MjSpec: edit and recompile
spec = mujoco.MjSpec.from_string(XML)
body = spec.worldbody.add_body(name="box", pos=[0, 0.5, 0.2])
body.add_freejoint()
body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 0.05, 0.05], rgba=[1, 0, 0, 1])
model2 = spec.compile()
print("spec: nbody", model.nbody, "->", model2.nbody, "| xml has box:", 'name="box"' in spec.to_xml())

# --- extras listed in the tables
print("mj_name2id:", mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "arm"), "| geom xpos", data.geom("ball").xpos.round(3))
print("xquat fields:", data.geom_xquat.shape, data.site_xquat.shape, data.xiquat.shape)
print("qfrc_inverse:", data.qfrc_inverse.shape, "| first contact pos/frame:", data.contact[0].pos.round(3), data.contact[0].frame[:3])
jacb = np.zeros((3, model.nv))
mujoco.mj_jacBody(model, data, jacb, None, model.body("arm").id)
model.opt.timestep = 0.001
q3 = np.zeros(4)
mujoco.mju_mat2Quat(q3, R)
qn = np.zeros(4)
mujoco.mju_negQuat(qn, q)
w3 = np.zeros(3)
mujoco.mju_quat2Vel(w3, q2, 0.5)
print("mat2Quat", q3.round(4), "| negQuat", qn.round(4), "| quat2Vel(90deg in 0.5 s)", w3.round(3))
from scipy.spatial.transform import Rotation
print("SciPy order q[[1,2,3,0]] ->", Rotation.from_quat(q[[1, 2, 3, 0]]).as_euler("xyz", degrees=True).round(1),
      "| back", Rotation.from_euler("z", 90, degrees=True).as_quat()[[3, 0, 1, 2]].round(4))
with mujoco.MjVfs() as vfs:
    vfs["p.xml"] = b"<mujoco><worldbody><geom size='.1'/></worldbody></mujoco>"
    print("MjVfs model ngeom:", mujoco.MjModel.from_xml_string("<mujoco><include file='p.xml'/></mujoco>", vfs=vfs).ngeom)
spec2 = mujoco.MjSpec.from_file(str(path))
spec2.add_actuator(name="m2", target="hinge", trntype=mujoco.mjtTrn.mjTRN_JOINT)
spec2.add_sensor(name="q", type=mujoco.mjtSensor.mjSENS_JOINTPOS, objtype=mujoco.mjtObj.mjOBJ_JOINT, objname="hinge")
spec2.delete(spec2.body("ball"))
m3 = spec2.compile()
d3 = mujoco.MjData(m3)
spec2.worldbody.add_body(name="new").add_geom(size=[0.05, 0, 0])
m3, d3 = spec2.recompile(m3, d3)
print("from_file/add/delete/recompile: nbody", m3.nbody, "nu", m3.nu, "nsensor", m3.nsensor)
