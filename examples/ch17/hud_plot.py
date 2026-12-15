"""A heads-up display (set_texts) and a live altitude plot (set_figures) in the passive viewer.

Run:  python hud_plot.py [--seconds 25]
"""
import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

import dronescene as ds

FONT, GRID = mujoco.mjtFontScale, mujoco.mjtGridPos
N = 250                                        # points kept in the plot (10 s at 25 Hz)

parser = argparse.ArgumentParser()
parser.add_argument("--seconds", type=float, default=25.0)
args = parser.parse_args()

model, data = ds.load_world()
pilot = ds.Autopilot(model)

fig = mujoco.MjvFigure()
mujoco.mjv_defaultFigure(fig)
fig.title = "altitude [m]"
fig.xlabel = "time [s]"
fig.linename[0], fig.linename[1] = "drone", "target"
fig.figurergba[:] = [0.05, 0.05, 0.08, 0.6]   # translucent dark background
fig.range[1] = [1.0, 2.0]                     # y axis; flg_extend lets it grow if needed
fig.yformat = "%.1f"
history = []                                  # (t, z, z_target)

with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
    start = time.time()
    while viewer.is_running() and time.time() - start < args.seconds:
        tic = time.time()
        pilot.step(model, data)
        step = round(data.time / 0.004)
        if step % 10 == 0:                     # 25 Hz is plenty for overlays
            s = ds.ql.read_state(data)
            err = np.linalg.norm(s["pos"] - pilot.target)
            history = (history + [(data.time, s["pos"][2], pilot.target[2])])[-N:]
            texts = [
                (FONT.mjFONTSCALE_150, GRID.mjGRID_TOPLEFT, "time\naltitude\nspeed\nerror",
                 f"{data.time:.1f} s\n{s['pos'][2]:.2f} m\n{np.linalg.norm(s['vel']):.2f} m/s\n"
                 f"{100 * err:.1f} cm"),
                (FONT.mjFONTSCALE_100, GRID.mjGRID_BOTTOMLEFT, "autopilot: figure eight", None),
            ]
            if err > 0.10:                     # an extra box only while it matters
                texts.append((FONT.mjFONTSCALE_200, GRID.mjGRID_TOP, "OFF TRACK", None))
            viewer.set_texts(texts)
            t, z, zt = np.array(history).T
            for line, y in enumerate([z, zt]):
                fig.linepnt[line] = len(t)
                fig.linedata[line][0:2 * len(t):2] = t      # x values
                fig.linedata[line][1:2 * len(t):2] = y      # y values
            fig.range[0] = [t[0], t[0] + N * 0.04]          # scrolling x axis
            vp = viewer.viewport                            # window size (None when headless)
            width = vp.width if vp is not None else 1200
            viewer.set_figures((mujoco.MjrRect(width - 650, 10, 640, 420), fig))
        viewer.sync()
        time.sleep(max(0.0, 0.004 - (time.time() - tic)))
ds.wait_for_viewer()
print(f"plotted {fig.linepnt[0]} points, last altitude {history[-1][1]:.3f} m")
