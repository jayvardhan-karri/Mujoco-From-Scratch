"""What does a bare <light/> get by default? And the headlight? (lesson 2.9)"""
import mujoco

model = mujoco.MjModel.from_xml_string("<mujoco><worldbody><light/></worldbody></mujoco>")

print("type:      ", mujoco.mjtLightType(model.light_type[0]).name)
print("pos, dir:  ", model.light_pos[0], model.light_dir[0])
print("diffuse:   ", model.light_diffuse[0])
print("specular:  ", model.light_specular[0])
print("ambient:   ", model.light_ambient[0])
print("castshadow:", model.light_castshadow[0], "  cutoff:", model.light_cutoff[0],
      "  exponent:", model.light_exponent[0])

head = model.vis.headlight
print("headlight active:", head.active, "(0 = false, 1 = true, 2 = auto)")
print("headlight ambient/diffuse/specular:", head.ambient, head.diffuse, head.specular)
