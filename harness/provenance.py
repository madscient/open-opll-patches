"""DLL の出どころを 1 行で出す。DLL を組んだ時刻と、その DLL があるリポジトリの HEAD の時刻・未コミットの変更を並べる。

組み上がりが HEAD より古いと、そのリポジトリの今のソースで測ったつもりで、古い版を測ることになる。
"""
import datetime
import hashlib
import subprocess
from pathlib import Path


def _git(root, *args):
    r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, encoding="utf-8")
    return r.stdout.strip() if r.returncode == 0 else ""


def describe(dll_path):
    path = Path(dll_path).resolve()
    sha = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    built = datetime.datetime.fromtimestamp(path.stat().st_mtime).astimezone()
    line = f"{path.name} sha256={sha} built {built:%Y-%m-%d %H:%M}"
    root = next((p for p in path.parents if (p / ".git").exists()), None)
    if root is None:
        return line + "; not in a git repository"
    head = _git(root, "log", "-1", "--format=%h %cI")
    if not head:
        return line + f"; {root.name}: git log failed"
    commit, when = head.split(" ", 1)
    head_time = datetime.datetime.fromisoformat(when)
    dirty = len([s for s in _git(root, "status", "--porcelain", "--untracked-files=no").splitlines() if s])
    line += f"; {root.name} HEAD {commit} {head_time:%Y-%m-%d %H:%M}, {dirty} modified files"
    if built < head_time:
        line += "; WARNING: the DLL is older than HEAD"
    return line
