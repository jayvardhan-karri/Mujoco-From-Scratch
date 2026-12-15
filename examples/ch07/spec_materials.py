"""Textures, materials and a skybox from code, then a rendered picture."""
import mujoco
from snapshot import snapshot, IMG_DIR

spec = mujoco.MjSpec()

# Skybox and a checker texture for the floor (like <texture> in <asset>)
spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                 builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                 rgb1=[0.4, 0.6, 0.8], rgb2=[0, 0, 0], width=512, height=512)
spec.add_texture(name="checker", type=mujoco.mjtTexture.mjTEXTURE_2D,
                 builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                 rgb1=[0.2, 0.3, 0.4], rgb2=[0.1, 0.2, 0.3], width=300, height=300)

# A material that uses the texture. textures[] has one slot per "role"; RGB is the colour map.
floor_mat = spec.add_material(name="floor_mat", texrepeat=[4, 4], texuniform=True, reflectance=0.2)
floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "checker"
spec.add_material(name="orange", rgba=[0.9, 0.5, 0.1, 1], specular=0.5, shininess=0.5)

world = spec.worldbody
world.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1], material="floor_mat")
world.add_light(pos=[0, -1, 3], dir=[0, 0.3, -1])
arm = world.add_body(name="arm", pos=[0, 0, 1.0])
arm.add_joint(name="hinge", axis=[0, 1, 0])
arm.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0, 0.5, 0, 0],
             size=[0.04, 0, 0], material="orange")
world.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0, 0, 0.5], size=[0.03, 0.5, 0])

model = spec.compile()
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
path = snapshot(model, data, IMG_DIR / "ch07" / "spec_pendulum.png",
                lookat=[0.1, 0, 0.6], distance=2.6, azimuth=120, elevation=-20)
print("textures:", model.ntex, " materials:", model.nmat, " saved", path.name)
