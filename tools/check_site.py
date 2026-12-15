"""Course consistency checker.

    .venv\\Scripts\\python.exe tools\\check_site.py            # static checks only
    .venv\\Scripts\\python.exe tools\\check_site.py --run      # also run every example

Static checks: every lesson in toc.js exists and has the right data-lesson,
internal links / images / videos / data-file paths resolve, no unescaped '<'
inside code blocks that looks like a raw XML tag.
--run: executes examples/**/*.py (viewer scripts via headless_check.py) with a
timeout and reports failures. Long-running scripts can be skipped by putting
'# check_site: skip' on their first lines.
"""
import argparse
import html.parser
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
PY = ROOT / ".venv" / "Scripts" / "python.exe"
if not PY.exists():
    PY = ROOT / ".venv" / "bin" / "python"


def load_toc():
    js = (SITE / "assets" / "toc.js").read_text(encoding="utf-8")
    local = SITE / "assets" / "toc.local.js"          # git-ignored local-only chapters, if present
    if local.exists():
        js += local.read_text(encoding="utf-8")
    lessons = re.findall(r'\{ id: "([^"]+)", title: "([^"]+)", file: "([^"]+)"', js)
    return lessons


class Collector(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.refs, self.datafiles, self.lesson = [], [], None
        self.in_code = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "body":
            self.lesson = a.get("data-lesson")
        for k in ("href", "src", "poster"):
            if k in a and a[k]:
                self.refs.append(a[k])
        if tag == "pre" and a.get("data-file"):
            self.datafiles.append(a["data-file"])


def static_checks():
    problems = []
    toc = load_toc()
    seen = set()
    for lid, title, fname in toc:
        p = SITE / "lessons" / fname
        if fname in seen:
            problems.append(f"duplicate file in toc: {fname}")
        seen.add(fname)
        if not p.exists():
            problems.append(f"MISSING lesson {lid}: {fname}")
            continue
        text = p.read_text(encoding="utf-8")
        c = Collector()
        try:
            c.feed(text)
        except Exception as e:  # noqa
            problems.append(f"{fname}: parse error {e}")
        if c.lesson != lid:
            problems.append(f"{fname}: data-lesson={c.lesson!r}, expected {lid!r}")
        for r in c.refs:
            if re.match(r"^(https?:|mailto:|#|data:)", r):
                continue
            target = (p.parent / r.split("#")[0]).resolve()
            if r.split("#")[0] and not target.exists():
                problems.append(f"{fname}: broken link/asset {r}")
        for df in c.datafiles:
            if not (ROOT / df).exists():
                problems.append(f"{fname}: data-file not found {df}")
        for m in re.finditer(r"<code[^>]*>(.*?)</code>", text, re.S):
            body = m.group(1)
            if re.search(r"<(?!/?(span|b|i|em|strong|mark|sub|sup)\b)[a-zA-Z/!?]", body):
                problems.append(f"{fname}: unescaped tag inside <code>: {body[:60]!r}")
                break
    extra = sorted({f.name for f in (SITE / "lessons").glob("*.html")} - seen)
    for e in extra:
        problems.append(f"lesson file not in toc: {e}")
    return toc, problems


# Scripts that are command-line tools needing arguments, or that fail on purpose
# to show an error. Kept here so the example files stay identical to the lessons.
NEEDS_ARGS = {"ch02/check_model.py", "ch02/render_model.py", "ch02/whats_wrong.py"}
EXPECT_ERROR = {"ch03/wrong_name.py", "ch03/save_last_xml_wrong_model.py", "ch07/xml_template_bug.py"}


def run_examples(timeout, only=None, exclude=None):
    results = []
    scripts = sorted((ROOT / "examples").rglob("*.py"))
    if only:
        scripts = [s for s in scripts if s.relative_to(ROOT / "examples").parts[0] in only]
    if exclude:
        scripts = [s for s in scripts if s.relative_to(ROOT / "examples").parts[0] not in exclude]
    for s in scripts:
        head = s.read_text(encoding="utf-8", errors="replace")[:600]
        rel = s.relative_to(ROOT / "examples").as_posix()
        if rel in EXPECT_ERROR:
            head += "\ncheck_site: expect-error"
        if "check_site: skip" in head or rel in NEEDS_ARGS:
            results.append((s, "SKIP", 0.0, ""))
            continue
        uses_viewer = "mujoco.viewer" in s.read_text(encoding="utf-8", errors="replace")
        cmd = [str(PY), str(ROOT / "tools" / "headless_check.py"), str(s)] if uses_viewer else [str(PY), str(s)]
        t0 = time.time()
        try:
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout,
                               encoding="utf-8", errors="replace", env={**__import__("os").environ, "MPLBACKEND": "Agg"})
            status = "OK" if r.returncode == 0 else "FAIL"
            if "check_site: expect-error" in head:
                status = "OK" if r.returncode != 0 else "FAIL"
            tail = (r.stderr or r.stdout)[-600:] if status == "FAIL" else ""
        except subprocess.TimeoutExpired:
            status, tail = "TIMEOUT", ""
        results.append((s, status, time.time() - t0, tail))
        print(f"{status:7s} {time.time()-t0:6.1f}s  {s.relative_to(ROOT)}", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument("--only", nargs="*", help="example folders to run, e.g. ch02 ch11")
    ap.add_argument("--exclude", nargs="*", help="example folders to skip")
    a = ap.parse_args()
    toc, problems = static_checks()
    print(f"{len(toc)} lessons in toc; {len(problems)} static problems")
    for p in problems:
        print("  -", p)
    if a.run:
        res = run_examples(a.timeout, a.only, a.exclude)
        bad = [r for r in res if r[1] in ("FAIL", "TIMEOUT")]
        print(f"\n{len(res)} scripts: {sum(r[1]=='OK' for r in res)} ok, {len(bad)} failed/timeout, "
              f"{sum(r[1]=='SKIP' for r in res)} skipped")
        for s, st, dt, tail in bad:
            print(f"\n=== {st}: {s.relative_to(ROOT)}\n{tail}")


if __name__ == "__main__":
    main()
