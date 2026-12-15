# check_site: skip   (runs a viewer script and saves one of its frames)
"""Run a viewer script and save the frame its window shows after --wait seconds.

    .venv\\Scripts\\python.exe examples\\ch17\\studio_screenshot.py shot.png --wait 8
        -- examples\\ch17\\studio_minimal_viewport.py --seconds 12

Studio with gfx="opengl_headless" (the mode this chapter uses) renders every
frame into a NumPy image and hands it to Window.Present(); we wrap Present() to
keep a copy. For a classic-viewer script pass --window "MuJoCo : quadrotor": that
window is copied with the Windows PrintWindow call. Either way nothing is read
from the screen, so other windows never end up in the picture.
"""
import argparse
import ctypes
import runpy
import sys
import threading
import time
from pathlib import Path

from mujoco.studio import window
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("png")
ap.add_argument("--wait", type=float, default=8.0, help="seconds after the first frame")
ap.add_argument("--width", type=int, default=0, help="resize to this width (0: keep)")
ap.add_argument("--window", default="", help="title of a classic-viewer window to copy instead")
split = sys.argv.index("--")                        # everything after -- is the script to run
a, script = ap.parse_args(sys.argv[1:split]), sys.argv[split + 1:]
present, first_frame, saved = window.Window.Present, None, False


def save(img):
    if a.width:
        img = img.resize((a.width, round(img.height * a.width / img.width)), Image.LANCZOS)
    img.save(a.png, optimize=True)
    print(f"saved {a.png} ({img.width} x {img.height})", flush=True)


def present_and_keep(self, pixels):
    global first_frame, saved
    present(self, pixels)
    first_frame = first_frame or time.perf_counter()
    if pixels is not None and not saved and time.perf_counter() - first_frame >= a.wait:
        save(Image.fromarray(pixels.copy()))
        saved = True


def print_window():                                  # Windows only
    user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
    hwnd = user32.FindWindowW(None, a.window)
    rect = (ctypes.c_long * 4)()
    user32.GetClientRect(hwnd, rect)
    w, h = rect[2], rect[3]
    hdc = user32.GetDC(hwnd)
    mem, bmp = gdi32.CreateCompatibleDC(hdc), gdi32.CreateCompatibleBitmap(hdc, w, h)
    gdi32.SelectObject(mem, bmp)
    user32.PrintWindow(hwnd, mem, 3)                 # 3 = client area, full content
    header = (ctypes.c_uint32 * 10)(40, w, -h, 1 | (32 << 16), 0, 0, 0, 0, 0, 0)
    buf = ctypes.create_string_buffer(w * h * 4)
    gdi32.GetDIBits(mem, bmp, 0, h, buf, header, 0)
    gdi32.DeleteObject(bmp), gdi32.DeleteDC(mem), user32.ReleaseDC(hwnd, hdc)
    save(Image.frombuffer("RGB", (w, h), buf, "raw", "BGRX", 0, 1))


if a.window:
    threading.Timer(a.wait, print_window).start()
else:
    window.Window.Present = present_and_keep
sys.argv = script
sys.path.insert(0, str(Path(script[0]).resolve().parent))
runpy.run_path(script[0], run_name="__main__")
