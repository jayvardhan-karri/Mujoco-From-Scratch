"""Run a heavy example (training run, benchmark, GPU job) while holding a machine-wide lock.

    .venv\\Scripts\\python.exe tools\\run_heavy.py examples\\ch10\\ppo_drone.py --steps 500000

At most RL_HEAVY_SLOTS (default 2) heavy processes run at a time on this machine, even when several people (or
authoring agents) work in the course folder at once: the lock is a file that is created
atomically; anyone else waits until it disappears. Output is streamed and also saved to
<script folder>/runs/logs/<script name>-<time>.log so real numbers can be copied into lessons.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The lock files are shared with the companion "RL From Scratch" course when it sits next to this one
# (same machine, same GPU), so jobs from both courses never pile up.
LOCK_DIR = ROOT.parents[1] / "RL From Scratch" / "_authoring"
if not LOCK_DIR.is_dir():
    LOCK_DIR = ROOT / "_authoring"
LOCK = LOCK_DIR / "heavy.lock"
# Number of heavy jobs allowed at the same time (slot files heavy.lock, heavy.2.lock, ...).
# 2 is safe on a 16-thread / 16 GB machine when each job uses <= 4 threads and <= 6 GB RAM.
SLOTS = int(os.environ.get("RL_HEAVY_SLOTS", "2"))
LOCKS = [LOCK] + [LOCK_DIR / f"heavy.{i}.lock" for i in range(2, SLOTS + 1)]
PY = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
STALE_AFTER = 4 * 3600  # seconds; a lock older than this is assumed to be left over


def acquire():
    """Wait for a free slot; return the path of the lock file now held (release with .unlink())."""
    waited = 0
    while True:
        owners = []
        for lock in LOCKS:
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{os.getpid()} {time.ctime()} {' '.join(sys.argv[1:])}".encode())
                os.close(fd)
                return lock
            except FileExistsError:
                try:
                    if time.time() - lock.stat().st_mtime > STALE_AFTER:
                        lock.unlink(missing_ok=True)
                        continue
                    owners.append(lock.read_text(errors="replace"))
                except FileNotFoundError:
                    continue
        if waited % 60 == 0:
            print(f"[run_heavy] waiting for a free slot; held by: {owners}", flush=True)
        time.sleep(5)
        waited += 5


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    script = Path(sys.argv[1]).resolve()
    logdir = script.parent / "runs" / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    log = logdir / f"{script.stem}-{time.strftime('%Y%m%d-%H%M%S')}.log"
    held = acquire()
    t0 = time.time()
    try:
        env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1"}
        with open(log, "w", encoding="utf-8") as f:
            p = subprocess.Popen([str(PY), str(script), *sys.argv[2:]], cwd=ROOT, env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding="utf-8", errors="replace")
            for line in p.stdout:
                sys.stdout.write(line)
                f.write(line)
            rc = p.wait()
    finally:
        held.unlink(missing_ok=True)
    print(f"[run_heavy] exit code {rc}, wall time {time.time() - t0:.1f} s, log: {log.relative_to(ROOT)}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
