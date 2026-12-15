"""Which GPU renders MuJoCo on this machine, and which viewer modes survive?

    .venv\\Scripts\\python.exe tools\\gpu_display_check.py          (Windows)
    .venv/bin/python tools/gpu_display_check.py                    (Ubuntu)
    ... tools/gpu_display_check.py --no-windows                    (skip the tests that open windows)

Made for laptops with two GPUs (an integrated GPU drives the screen, an NVIDIA GPU renders), where a
program can quietly end up on the weaker GPU or a window can fail to open. Every test runs in its own
child process, so one crash cannot stop the others, and every window closes by itself after ~2 s.

  1. system      OS, Python, MuJoCo, NVIDIA driver, desktop session (Wayland or Xorg on Linux)
  2. classic     mujoco.Renderer (the OpenGL path of the classic viewer): which GPU answers?
  3. headless    Linux only: MUJOCO_GL=egl and MUJOCO_GL=osmesa (no window, no display needed)
  4. studio      MuJoCo Studio window with each --gfx mode, then the browser viewer (gfx="web")

Nothing is changed on the machine; the script only reads settings and opens short-lived windows.
"""
import argparse
import os
import platform
import shutil
import subprocess
import sys
import time

TINY = """<mujoco><worldbody><light pos="0 0 3"/><geom type="plane" size="2 2 .1"/>
<body pos="0 0 1"><freejoint/><geom type="box" size=".1 .1 .1" rgba=".8 .3 .2 1"/></body>
</worldbody></mujoco>"""
STUDIO_MODES = ["", "opengl", "opengl_headless", "vulkan"]   # "" = Studio's default choice
SECONDS = 2.0


# ----------------------------------------------------------------------------- child tests
def child_classic():
    import mujoco
    m = mujoco.MjModel.from_xml_string(TINY)
    d = mujoco.MjData(m)
    with mujoco.Renderer(m, 120, 160) as r:
        mujoco.mj_forward(m, d)
        r.update_scene(d)
        img = r.render()
        r._gl_context.make_current()                      # the Renderer's own OpenGL context
        from OpenGL import GL
        vendor = GL.glGetString(GL.GL_VENDOR).decode()
        renderer = GL.glGetString(GL.GL_RENDERER).decode()
    print(f"RESULT OK | {renderer} ({vendor}) | image mean {img.mean():.0f}")


def child_studio(gfx):
    import mujoco
    from mujoco.studio import launch_native, launch_web, viewer_protocol
    m = mujoco.MjModel.from_xml_string(TINY)
    d = mujoco.MjData(m)
    if gfx == "web":
        config = viewer_protocol.ViewerConfig(title="gpu check", gfx="web", private=True)
        launcher = launch_web.launch
    else:
        config = viewer_protocol.ViewerConfig(title=f"gpu check: gfx={gfx or 'default'}",
                                              width=640, height=400, gfx=gfx)
        launcher = launch_native.launch
    frames, t0 = 0, time.perf_counter()
    with launcher(config, plugins=[]) as handle:
        while handle.is_running() and time.perf_counter() - t0 < SECONDS:
            m, d = handle.sync(m, d)
            mujoco.mj_step(m, d)
            frames += 1
            time.sleep(1 / 60)
    alive = time.perf_counter() - t0
    if alive < SECONDS * 0.9:
        print(f"RESULT FAIL | window closed after {alive:.1f} s ({frames} frames)")
    else:
        print(f"RESULT OK | ran {alive:.1f} s, {frames} frames")


# ----------------------------------------------------------------------------- parent
def run_child(args, env_extra=None, timeout=90):
    env = dict(os.environ, **(env_extra or {}))
    cmd = [sys.executable, os.path.abspath(__file__), "--child", *args]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return "FAIL", f"no answer after {timeout} s"
    lines = (p.stdout + p.stderr).strip().splitlines()
    for line in lines:
        if line.startswith("RESULT "):
            status, _, detail = line[7:].partition(" | ")
            return status, detail
    errors = [ln for ln in lines if "Error" in ln or "error" in ln]
    last = (errors or lines or [f"exit code {p.returncode}"])[-1]
    return "FAIL", f"{last.strip()[:150]} (exit code {p.returncode})"


def sh(cmd):
    exe = shutil.which(cmd[0])
    if not exe:
        return None
    try:
        return subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None


def windows_gpu_preference():
    """Per-app choice from Settings > System > Display > Graphics (read only)."""
    import winreg
    try:
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\DirectX\UserGpuPreferences")
    except OSError:
        key = None
    names = {sys.executable, getattr(sys, "_base_executable", sys.executable)}
    found = {}
    for exe in names:
        try:
            value, _ = winreg.QueryValueEx(key, exe) if key else ("", None)
        except OSError:
            value = ""
        if not value:
            value = "not set (Windows/driver decides)"
        found[exe] = {"GpuPreference=1;": "power saving (integrated GPU)",
                      "GpuPreference=2;": "high performance (NVIDIA GPU)",
                      "GpuPreference=0;": "let Windows decide"}.get(value, value)
    return found


def show(label, status, detail):
    print(f"  {label:<26} {status:<5} {detail}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-windows", action="store_true", help="skip the tests that open windows")
    ap.add_argument("--child", nargs="+", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        kind = args.child[0]
        if kind == "classic":
            child_classic()
        else:
            child_studio(args.child[1] if len(args.child) > 1 else "")
        return

    import mujoco
    linux = sys.platform.startswith("linux")
    print("1. System")
    print(f"  OS        {platform.platform()}")
    print(f"  Python    {sys.version.split()[0]}  ({sys.executable})")
    print(f"  MuJoCo    {mujoco.__version__}")
    smi = sh(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    print(f"  NVIDIA    {smi or 'nvidia-smi not found (no NVIDIA driver?)'}")
    if linux:
        print(f"  Session   XDG_SESSION_TYPE={os.environ.get('XDG_SESSION_TYPE', '?')}  "
              f"DISPLAY={os.environ.get('DISPLAY', '-')}  WAYLAND_DISPLAY={os.environ.get('WAYLAND_DISPLAY', '-')}")
        prime = sh(["prime-select", "query"])
        print(f"  PRIME     prime-select query: {prime or 'not installed'}")
        glx = sh(["glxinfo", "-B"])
        rend = [ln.split(":", 1)[1].strip() for ln in (glx or "").splitlines() if "OpenGL renderer" in ln]
        print(f"  Desktop   glxinfo -B renderer: {rend[0] if rend else 'glxinfo not installed (sudo apt install mesa-utils)'}")
    elif sys.platform == "win32":
        for exe, pref in windows_gpu_preference().items():
            print(f"  GPU pref  {pref}  <- {exe}")
    print(f"  MUJOCO_GL {os.environ.get('MUJOCO_GL', '(not set)')}")

    print("\n2. Classic OpenGL path (mujoco.Renderer, same as mujoco.viewer)")
    if args.no_windows and not os.environ.get("MUJOCO_GL"):
        show("default", "SKIP", "--no-windows (set MUJOCO_GL=egl to test without a window)")
    else:
        show("default", *run_child(["classic"]))
    if linux:
        show("default + prime-run vars", *run_child(["classic"], {
            "__NV_PRIME_RENDER_OFFLOAD": "1", "__GLX_VENDOR_LIBRARY_NAME": "nvidia"}))
        print("\n3. Headless (no window, no display)")
        for gl in ["egl", "osmesa"]:
            show(f"MUJOCO_GL={gl}", *run_child(["classic"], {"MUJOCO_GL": gl, "PYOPENGL_PLATFORM": gl}))

    print(f"\n{'4' if linux else '3'}. MuJoCo Studio")
    results = {}
    for gfx in STUDIO_MODES:
        label = f"gfx={gfx or '(default)'}"
        if args.no_windows and gfx != "web":
            show(label, "SKIP", "--no-windows")
            continue
        results[gfx] = run_child(["studio", gfx])
        show(label, *results[gfx])
    show("gfx=web (browser viewer)", *run_child(["studio", "web"]))

    print("\nWhat to do")
    classic_gpu = run_child(["classic"])[1] if not args.no_windows else ""
    if "NVIDIA" not in classic_gpu.upper() and classic_gpu:
        if sys.platform == "win32":
            print("  - The classic path renders on the integrated GPU. To use the NVIDIA GPU: Settings > System >\n"
                  "    Display > Graphics > add the python.exe shown above > Options > High performance.")
        elif linux:
            print("  - The classic path renders on the integrated GPU. Run with `prime-run python ...` (or the two\n"
                  "    __NV_PRIME_* / __GLX_* variables above), or `sudo prime-select nvidia` and log in again.")
    bad = [g or "default" for g, (s, _) in results.items() if s != "OK"]
    good = [g or "default" for g, (s, _) in results.items() if s == "OK"]
    if bad and good:
        print(f"  - Studio windows fail with gfx={', '.join(bad)} but work with gfx={', '.join(good)}:\n"
              f"    pass --gfx={good[-1] if 'opengl_headless' not in good else 'opengl_headless'} "
              f"(command line) or gfx=\"...\" in ViewerConfig.")
    if linux and os.environ.get("XDG_SESSION_TYPE") == "wayland" and bad:
        print("  - You are in a Wayland session. If Studio windows misbehave, log out and pick\n"
              "    'Ubuntu on Xorg' on the login screen (gear icon), as for Gazebo.")
    if not bad and results:
        print("  - Every Studio mode works here.")


if __name__ == "__main__":
    main()
