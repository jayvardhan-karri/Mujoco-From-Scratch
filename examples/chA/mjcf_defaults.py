"""Print the default values MuJoCo 4.1 gives to attributes you did not write.

Every value in the MJCF cheat sheet (appendix A.1) comes from this program.
"""
import mujoco
import numpy as np

XML = """
<mujoco>
  <worldbody>
    <light/>
    <camera name="cam"/>
    <body name="b">
      <joint name="j"/>
      <geom name="g" size=".1"/>
      <site name="s"/>
    </body>
  </worldbody>
  <actuator><motor name="a" joint="j"/></actuator>
</mujoco>
"""
np.set_printoptions(precision=4, suppress=True)
m = mujoco.MjModel.from_xml_string(XML)
o = m.opt
E = lambda enum, v: enum(int(v)).name  # enum value -> name

print("== option")
print("timestep", o.timestep, "| gravity", o.gravity, "| integrator", E(mujoco.mjtIntegrator, o.integrator))
print("solver", E(mujoco.mjtSolver, o.solver), "| iterations", o.iterations, "| cone", E(mujoco.mjtCone, o.cone),
      "| impratio", o.impratio)
print("density", o.density, "| viscosity", o.viscosity, "| wind", o.wind,
      "| fricmix", E(mujoco.mjtFricMix, o.fricmix), "| solmix", E(mujoco.mjtSolMix, o.solmix))
print("== geom")
print("type", E(mujoco.mjtGeom, m.geom_type[0]), "| friction", m.geom_friction[0], "| condim", m.geom_condim[0],
      "| contype/conaffinity", m.geom_contype[0], m.geom_conaffinity[0])
print("solref", m.geom_solref[0], "| solimp", m.geom_solimp[0], "| margin", m.geom_margin[0],
      "| rgba", m.geom_rgba[0], "| group", m.geom_group[0])
print("mass of r=0.1 sphere", round(m.body_mass[1], 4), "(density 1000 * 4/3 pi r^3)")
print("== joint")
print("type", E(mujoco.mjtJoint, m.jnt_type[0]), "| axis", m.jnt_axis[0], "| limited", m.jnt_limited[0],
      "| damping", m.dof_damping[0], "| stiffness", m.jnt_stiffness[0], "| armature", m.dof_armature[0],
      "| frictionloss", m.dof_frictionloss[0])
print("== actuator (motor)")
print("gear", m.actuator_gear[0][:1], "| ctrllimited", m.actuator_ctrllimited[0], "| ctrlrange", m.actuator_ctrlrange[0])
print("== site / camera / light")
print("site size", m.site_size[0], "| site type", E(mujoco.mjtGeom, m.site_type[0]))
print("camera fovy", m.cam_fovy[0], "| light diffuse", m.light_diffuse[0], "| light castshadow", m.light_castshadow[0])
print("== visual")
print("offwidth x offheight", m.vis.global_.offwidth, "x", m.vis.global_.offheight,
      "| shadowsize", m.vis.quality.shadowsize)
spec = mujoco.MjSpec()
print("== compiler (MjSpec defaults)")
print("degree", spec.compiler.degree, "| autolimits", spec.compiler.autolimits,
      "| inertiafromgeom", spec.compiler.inertiafromgeom)
