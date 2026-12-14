"""Commit and push a run folder from inside a running job (for example on Kaggle).

Failures here never stop the experiment: they print a warning and the run carries on.
The commit author is taken from GIT_USER_NAME / GIT_USER_EMAIL if set, then from the
local git config, then from the author of the latest commit in the repo.
"""

import os
import re
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
_last_push = 0.0


def _git(*args, check=True):
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}  # never hang waiting for a password
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=check, env=env)


def _mask(text: str) -> str:
    """Hide any token embedded in a remote URL before printing git output."""
    return re.sub(r"https://[^@\s/]+@", "https://***@", text or "")


def _identity():
    name = os.environ.get("GIT_USER_NAME") or _git("config", "user.name", check=False).stdout.strip()
    email = os.environ.get("GIT_USER_EMAIL") or _git("config", "user.email", check=False).stdout.strip()
    if not name or not email:
        last = _git("log", "-1", "--format=%an%n%ae", check=False).stdout.strip().splitlines()
        if len(last) == 2:
            name, email = name or last[0], email or last[1]
    return name, email


def push_run(run_dir, message: str, min_interval: float = 0.0) -> bool:
    """Commit everything under run_dir and push. Returns True if a push happened.

    min_interval: skip if the last successful push was less than this many seconds ago.
    """
    global _last_push
    if min_interval and time.time() - _last_push < min_interval:
        return False
    try:
        run_dir = Path(run_dir).resolve()
        rel = run_dir.relative_to(REPO)
    except ValueError:
        print(f"[git] {run_dir} is outside the repo, not pushing. Use an --out inside the repo.")
        return False
    try:
        name, email = _identity()
        if not name or not email:
            print("[git] no commit identity found. Set GIT_USER_NAME and GIT_USER_EMAIL.")
            return False
        ident = ["-c", f"user.name={name}", "-c", f"user.email={email}"]
        _git("add", "--", str(rel))
        branch = _git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
        if _git("diff", "--cached", "--quiet", "--", str(rel), check=False).returncode != 0:
            _git(*ident, "commit", "-q", "-m", message, "--", str(rel))
        else:
            # Nothing new to commit. Still push if an earlier push failed and left commits behind.
            ahead = _git("rev-list", "--count", f"origin/{branch}..HEAD", check=False).stdout.strip()
            if ahead in ("", "0"):
                return False
        # Another notebook may have pushed its own run folder in the meantime.
        _git(*ident, "pull", "-q", "--rebase", "--autostash", "origin", branch)
        _git("push", "-q", "origin", branch)
        _last_push = time.time()
        print(f"[git] pushed: {message}", flush=True)
        return True
    except subprocess.CalledProcessError as e:
        _git("rebase", "--abort", check=False)
        print(f"[git] WARNING: push failed, run continues. {_mask(e.stderr).strip()[-400:]}", flush=True)
        return False
