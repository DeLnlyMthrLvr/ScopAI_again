import io
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]


@pytest.fixture
def repo(tmp_path):
    """A small repository with one release, v1.0.1, made the way GitHub or git does it."""
    root = tmp_path / "repo"
    (root / "src/scopai").mkdir(parents=True)
    shutil.copy(HERE / "src/scopai/version.py", root / "src/scopai")
    shutil.copy(HERE / ".gitattributes", root)
    git(root, "init", "-q")
    git(root, "add", ".")
    git(root, "commit", "-qm", "one")
    return root


def git(root, *args):
    who = ["-c", "user.name=a", "-c", "user.email=a@b", "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false"]
    return subprocess.run(["git", *who, "-C", str(root), *args], check=True, capture_output=True).stdout


def ask(root, **env):
    env = {k: v for k, v in os.environ.items() if k != "SCOPAI_VERSION"} | env
    run = [sys.executable, str(root / "src/scopai/version.py")]
    return subprocess.run(run, env=env, check=True, capture_output=True, text=True).stdout.strip()


@pytest.mark.parametrize("tag", [["tag", "v1.0.1"], ["tag", "-am", "release", "v1.0.1"]])
def test_a_release_is_its_tag(repo, tag):
    git(repo, *tag)
    assert ask(repo) == "v1.0.1"
    git(repo, "commit", "-qm", "two", "--allow-empty")
    assert ask(repo).startswith("v1.0.1-1-g")
    git(repo, "checkout", "-q", "v1.0.1")
    git(repo, "gc", "-q")
    assert ask(repo) == "v1.0.1"


def test_a_downloaded_release_knows_its_tag(repo, tmp_path):
    git(repo, "tag", "v1.0.1")
    tarfile.open(fileobj=io.BytesIO(git(repo, "archive", "v1.0.1"))).extractall(tmp_path / "download", filter="data")
    assert ask(tmp_path / "download") == "v1.0.1"


def test_other_ways(repo):
    assert len(ask(repo)) == 7  # no release yet: the commit
    (repo / "VERSION").write_text("v1.0.2\n")
    assert ask(repo) == "v1.0.2"
    assert ask(repo, SCOPAI_VERSION="v1.0.3") == "v1.0.3"
    (repo / "VERSION").unlink()
    shutil.rmtree(repo / ".git")
    assert ask(repo) == ""
