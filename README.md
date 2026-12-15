# MuJoCo From Scratch

A course for learning MuJoCo 4.1 with Python 3.12, from a falling box to arms, drones, legged robots and the
robots of MuJoCo Menagerie, plus GPU simulation with MJX and MuJoCo Warp, building your own viewers (classic, notebook,
MuJoCo Studio) and a bridge to ROS 2 Jazzy. 147 lessons, ~500 runnable examples.

This course teaches MuJoCo, not reinforcement learning: chapter 13 is a short overview of what RL with MuJoCo looks
like, with a few runnable examples.

The format (short atomic lessons, coloured boxes, quizzes with hidden solutions) is inspired by
[learncpp.com](https://www.learncpp.com). This course is independent and not affiliated with it.

**Read it online:** https://jayvardhan-karri.github.io/Mujoco-From-Scratch/ (no install needed to read; you need
the setup below to run the examples).

**Get the code:**

```powershell
git clone https://github.com/jayvardhan-karri/Mujoco-From-Scratch.git
cd Mujoco-From-Scratch
git clone https://github.com/google-deepmind/mujoco_menagerie.git third_party/mujoco_menagerie   # robot models (chapter 9 on)
```

The project folder can have any name and live anywhere; the commands below assume you are inside it.

---

## 1. Open the course (website)

**Easiest:** double-click `start-course.bat` in this folder. It starts a local server and opens
http://localhost:8765 in your browser. Close the window (or press Ctrl+C) to stop it.

**From PowerShell (pwsh):**

```powershell
cd "path\to\Mujoco-From-Scratch"   # your project folder
```

```powershell
.\start-course.ps1
```

Options: `.\start-course.ps1 -Port 9000` (another port), `.\start-course.ps1 -NoBrowser` (don't open a tab).

**Without the script** (same thing, by hand):

```powershell
.venv\Scripts\python.exe -m http.server 8765 --directory site
```

then open http://localhost:8765 . If the browser shows an old look after an update, press **Ctrl+F5**.

> Opening `site\index.html` directly by double-click also mostly works, but the server is recommended
> (videos and some links behave better). Syntax colouring needs an internet connection.

---

## 2. Activate the Python environment (venv)

The course uses the virtual environment in `.venv` (Python 3.12.13, MuJoCo 4.1.0, plus NumPy, Matplotlib,
Gymnasium, Stable-Baselines3, MJX, MuJoCo Warp…). Lesson 0.5 explains venvs in detail.

**Activate** (your prompt then starts with `(.venv)` and `python` means this venv):

```powershell
cd "path\to\Mujoco-From-Scratch"   # your project folder
```

```powershell
.venv\Scripts\Activate.ps1
```

Check it:

```powershell
python -c "import sys, mujoco; print(sys.executable); print('mujoco', mujoco.__version__)"
```

**Deactivate:**

```powershell
deactivate
```

**If activation is blocked** with "running scripts is disabled on this system", allow local scripts for your
user once (this machine currently allows them already):

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

**No activation needed** if you call the venv's Python directly — every command in the lessons works this way:

```powershell
.venv\Scripts\python.exe examples\ch00\hello_mujoco.py
```

---

## 3. Run examples

From the project folder (with the venv activated, `python` is enough instead of `.venv\Scripts\python.exe`):

```powershell
python examples\ch00\first_simulation.py
```

```powershell
python examples\ch11\obstacle_course.py
```

Open any model in the interactive viewer:

```powershell
python -m mujoco.viewer --mjcf=examples\ch11\quadrotor.xml
```

Menagerie robots (cloned in `third_party\mujoco_menagerie`):

```powershell
python -m mujoco.viewer --mjcf=third_party\mujoco_menagerie\skydio_x2\scene.xml
```

The new MuJoCo Studio viewer (MuJoCo 4):

```powershell
mujoco-studio
```

---

## 4. Maintenance tools

| Command | What it does |
|---|---|
| `python tools\check_site.py` | Check every lesson: missing pages, broken links/images, code formatting |
| `python tools\check_site.py --run` | Also run every example script (takes a few minutes) |
| `python tools\check_site.py --run --only ch11` | Run only one chapter's examples |
| `python tools\headless_check.py examples\ch04\passive_viewer.py` | Run a viewer script without opening a window |
| `python tools\run_heavy.py examples\ch16\drone_swarm.py` | Run a GPU-heavy script one at a time (shared lock), with a log |
| `python tools\gpu_display_check.py` | Which GPU renders MuJoCo, and which viewer / Studio modes work on this machine |
| `python tools\build_fonts.py` | Rebuild `site/assets/fonts-embedded.css` after changing the bundled fonts |

Reinstall / update packages (needs [uv](https://docs.astral.sh/uv/)):

```powershell
uv pip install --python .venv\Scripts\python.exe --upgrade mujoco
```

Recreate the venv from scratch if it ever breaks (pinned versions are in `requirements.txt` and
`requirements-rl.txt`):

```powershell
uv venv --python 3.12 .venv
```

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements-rl.txt
```

(`requirements-rl.txt` includes `requirements.txt` and adds the RL and GPU packages: Gymnasium, Stable-Baselines3,
PyTorch, MJX and MuJoCo Warp. Install only `requirements.txt` if you skip chapters 13 and 16.)

Update Menagerie:

```powershell
git -C third_party\mujoco_menagerie pull
```

---

## 5. Set up on Ubuntu 24.04 (for ROS 2 Jazzy later)

Lesson 0.9 explains each step. In a terminal, from the project folder:

```bash
sudo apt install -y python3.12-venv git curl
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-rl.txt
git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie.git third_party/mujoco_menagerie
source .venv/bin/activate
python -m http.server 8765 --directory site      # then open http://localhost:8765
```

Headless rendering on a server without a display: `export MUJOCO_GL=egl`. For ROS 2 (`rclpy`) see lesson 14.2.

---

## 6. Publish as a GitHub Pages site

The website is fully static (HTML, CSS, JS, images, videos), so it can be hosted free on GitHub Pages.
`.github/workflows/pages.yml` deploys the `site/` folder on every push to `main`, and `.gitignore` keeps out
`.venv/` and `third_party/` (Menagerie is re-cloned, not committed).

One-time steps: create the GitHub repository, push this folder, then in the repository go to
**Settings → Pages → Source: GitHub Actions**. The site appears at `https://<username>.github.io/<repo-name>/`.

---

## Folder layout

| Path | What it is |
|---|---|
| `start-course.ps1` / `start-course.bat` | Start the course website |
| `requirements.txt` / `requirements-rl.txt` | Pinned Python packages (core / plus chapters 13 and 16) |
| `.github/workflows/pages.yml` | GitHub Pages deployment of `site/` |
| `site/` | The course website (`index.html`, `lessons/`, `img/`, `assets/`) |
| `examples/chNN/` | Every complete program and model from the lessons, by chapter |
| `third_party/mujoco_menagerie/` | DeepMind's robot model collection (git clone) |
| `tools/` | `check_site.py` (site + example checker), `headless_check.py` (fake viewer), `run_heavy.py` (GPU job lock), `build_fonts.py` (offline fonts) |
| `site/assets/fonts/` | Bundled fonts: Literata (text), Noto Sans Mono and Cousine (code); SIL Open Font License, licences included |
| `.venv/` | Python 3.12 environment with MuJoCo 4.1 and the course packages |
| `_authoring/` | Local notes used while writing (not published: excluded by `.gitignore`) |
| `MUJOCO_LOG.TXT` | MuJoCo's own warning log (lesson 2.7 explains it); safe to delete |

---

## Licence

- **Code** (`examples/`, `tools/`, site scripts and styles): [Apache License 2.0](LICENSE).
- **Lesson text, figures, images and videos**: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Reuse and
  adapt freely, with credit to "MuJoCo From Scratch".
- **Fonts**: SIL Open Font License 1.1 (licences in `site/assets/fonts/`). MuJoCo and Menagerie are not included and
  keep their own licences.

Details: [`LICENSE-CONTENT.md`](LICENSE-CONTENT.md).
