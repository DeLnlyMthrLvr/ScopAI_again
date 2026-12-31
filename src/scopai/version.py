"""Which release this is, for example v1.0.1. Saved with every match.

Found in this order: SCOPAI_VERSION, the file VERSION (written when the Docker image is
built), git, and the name that git puts into a downloaded release. A release is exactly
its tag; code after it looks like v1.0.1-3-gab12cd3.

Runs on its own too, because the image is built with it: python version.py
"""
import os
import re
import subprocess
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_ARCHIVE = "$Format:%D$"  # .gitattributes: git fills this in when it packs a release


def _written():
    path = ROOT / "VERSION"
    return path.read_text(encoding="utf-8").strip() if path.is_file() else ""


def _git():
    if not (ROOT / ".git").exists():
        return ""
    ask = ["git", "-c", "safe.directory=*", "-C", str(ROOT), "describe", "--tags", "--always"]
    try:
        return subprocess.run(ask, capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _archive():
    tag = re.search(r"tag: ([^,\s]+)", _ARCHIVE)
    return tag[1] if tag else ""


@lru_cache(1)
def version():
    """The release, or "" if nobody can tell."""
    return os.environ.get("SCOPAI_VERSION", "").strip() or _written() or _git() or _archive()


if __name__ == "__main__":
    print(version())
