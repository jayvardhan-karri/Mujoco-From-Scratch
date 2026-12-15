from pathlib import Path

import mujoco
import numpy as np

np.set_printoptions(precision=3, suppress=True)     # shorter, tidier printing

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "double_pendulum.xml"))
data = mujoco.MjData(model)

data.qpos[:] = [np.pi / 2, 0.0]     # shoulder at 90 degrees, elbow straight
mujoco.mj_forward(model, data)      # fill in all world-frame quantities

lower = model.body("lower").id
print("body frame origin  xpos :", data.xpos[lower])
print("body orientation   xquat:", data.xquat[lower])
print("rotation matrix    xmat :", data.xmat[lower])       # 9 numbers, row by row
R = data.xmat[lower].reshape(3, 3)
print("as 3x3:\n", R)
print("body centre of mass xipos:", data.xipos[lower])

rod = model.geom("lower_rod").id
print("geom centre  geom_xpos:", data.geom_xpos[rod])
print("tip site     site_xpos:", data.site_xpos[model.site("tip").id])

# The columns of R are the body's own x, y, z axes written in world coordinates
print("body z-axis in world:", R[:, 2])

# A point given in the body's own frame -> world frame:  p_world = xpos + R @ p_local
print("tip computed by hand:", data.xpos[lower] + R @ np.array([0.0, 0.0, -0.5]))

# Centre of mass of a body plus everything attached below it
print("COM of both links (subtree_com of 'upper'):", data.subtree_com[model.body("upper").id])
