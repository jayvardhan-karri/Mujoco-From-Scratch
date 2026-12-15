# check_site: skip   (needs a running web viewer and Microsoft Edge or Chrome)
"""Photograph a page (e.g. Studio's web viewer) with a headless browser, in real time.

    .venv\\Scripts\\python.exe examples\\ch17\\studio_web_screenshot.py http://localhost:8080/ web.png --wait 10

Starts Edge/Chrome headless with a throw-away profile, opens the URL, waits,
and saves a PNG through the DevTools protocol (websockets ships with Studio).
"""
import argparse
import base64
import json
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

from websockets.sync.client import connect

BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            "google-chrome", "chromium", "microsoft-edge"]

ap = argparse.ArgumentParser()
ap.add_argument("url")
ap.add_argument("png")
ap.add_argument("--wait", type=float, default=10.0, help="seconds to let the page load and run")
ap.add_argument("--size", default="1280,720")
ap.add_argument("--dark", action="store_true", help="ask the page for prefers-color-scheme: dark")
ap.add_argument("--press", default="", help="letters to type into the page before the screenshot")
a = ap.parse_args()

exe = next(b for b in BROWSERS if Path(b).exists() or shutil.which(b))
profile = tempfile.mkdtemp(prefix="cdp_")
port = 9333
browser = subprocess.Popen([exe, "--headless=new", f"--remote-debugging-port={port}",
                            f"--user-data-dir={profile}", "--no-first-run", "--disable-extensions",
                            f"--window-size={a.size}", "about:blank"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(50):                                  # wait for the DevTools endpoint
        try:
            pages = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json"))
            break
        except OSError:
            time.sleep(0.2)
    page = next(p for p in pages if p["type"] == "page")
    with connect(page["webSocketDebuggerUrl"], max_size=None) as ws:
        def call(method, **params):
            call.id = getattr(call, "id", 0) + 1
            ws.send(json.dumps({"id": call.id, "method": method, "params": params}))
            while True:
                reply = json.loads(ws.recv())
                if reply.get("id") == call.id:
                    return reply.get("result", {})
        if a.dark:
            call("Emulation.setEmulatedMedia",
                 features=[{"name": "prefers-color-scheme", "value": "dark"}])
        call("Page.navigate", url=a.url)
        time.sleep(a.wait)
        for ch in a.press:                               # e.g. "H": a key press, as a user would
            for kind in ("keyDown", "keyUp"):
                call("Input.dispatchKeyEvent", type=kind, key=ch.lower(), code=f"Key{ch.upper()}",
                     windowsVirtualKeyCode=ord(ch.upper()))
            time.sleep(1.0)
        shot = call("Page.captureScreenshot", format="png")
    Path(a.png).write_bytes(base64.b64decode(shot["data"]))
    print(f"saved {a.png}")
finally:
    browser.terminate()
    browser.wait(timeout=20)
    shutil.rmtree(profile, ignore_errors=True)
