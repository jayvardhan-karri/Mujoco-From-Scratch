"""Stretch the Panda out to the edge of its workspace and watch the Jacobian lose rank."""
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

from panda_utils import load_panda

model, data = load_panda()
site_id = model.site("ee").id
shoulder = np.array([0, 0, 0.333])          # joint2 axis (link1 is 0.333 m above the base)
jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))

BENT = np.array([0, 0.3, 0, -2.2, 0, 2.5, 0])
STRETCHED = np.array([0, 1.0, 0, -0.467, 0, 2.957, 0])   # hand as far from the shoulder as it gets

blend = np.linspace(0, 1, 201)
reach, manip, sigma_min, qdot_norm = [], [], [], []
for s in blend:
    data.qpos[:7] = BENT + s * (STRETCHED - BENT)
    mujoco.mj_forward(model, data)          # kinematics + what mj_jacSite needs
    mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
    Jp = jacp[:, :7]                        # position Jacobian of the 7 arm joints (3x7)
    outward = data.site_xpos[site_id] - shoulder
    reach.append(np.linalg.norm(outward))
    manip.append(np.sqrt(np.linalg.det(Jp @ Jp.T)))          # Yoshikawa manipulability
    sigma_min.append(np.linalg.svd(Jp, compute_uv=False).min())
    v = 0.1 * outward / np.linalg.norm(outward)              # move outward at 0.1 m/s
    qdot_norm.append(np.linalg.norm(np.linalg.pinv(Jp) @ v))  # joint speed this needs

for k in [0, 100, 180, 195, 199, 200]:
    print(f"s = {blend[k]:.3f}  reach = {reach[k]:.4f} m  manipulability = {manip[k]:.5f}  "
          f"sigma_min = {sigma_min[k]:.5f}  |qdot| = {qdot_norm[k]:9.2f} rad/s")

fig, ax = plt.subplots(2, 1, figsize=(6.4, 4.8), sharex=True)
ax[0].plot(blend, manip, label="manipulability $\\sqrt{\\det(J J^T)}$")
ax[0].plot(blend, sigma_min, label="smallest singular value")
ax[0].legend(fontsize=8)
ax[1].semilogy(blend, qdot_norm)
ax[1].set_ylabel("|qdot| for 0.1 m/s\noutward (rad/s)")
ax[1].set_xlabel("blend s   (0 = bent pose, 1 = fully stretched)")
fig.tight_layout()
fig.savefig(Path(__file__).resolve().parents[2] / "site/img/ch10/singularity.png", dpi=110)
