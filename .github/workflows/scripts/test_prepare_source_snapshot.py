"""Exercise snapshot preparation against real linear and merged Git histories."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).with_name("prepare_source_snapshot.sh")
GIT = shutil.which("git") or "git"
BASH = str(Path(GIT).parents[1] / "bin/bash.exe") if os.name == "nt" else shutil.which("bash") or "bash"


def git(repo, *args, check=True):
    return subprocess.run([GIT, *args], cwd=repo, capture_output=True, text=True, check=check)


def commit(repo, name, content):
    (repo / name).write_text(content, encoding="utf-8")
    git(repo, "add", name)
    git(repo, "commit", "-m", content)
    return git(repo, "rev-parse", "HEAD").stdout.strip()


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-b", "main")
    git(tmp_path, "config", "user.name", "Snapshot Test")
    git(tmp_path, "config", "user.email", "snapshot@example.com")
    git(tmp_path, "config", "commit.gpgsign", "false")
    commit(tmp_path, "shared.txt", "base\n")
    return tmp_path


def prepare(repo, base):
    return subprocess.run([BASH, SCRIPT.as_posix(), base], cwd=repo, capture_output=True, text=True)


def test_preserves_merge_resolution_that_plain_rebase_cannot_replay(repo):
    git(repo, "checkout", "-b", "feature")
    commit(repo, "shared.txt", "feature\n")
    git(repo, "checkout", "main")
    base = commit(repo, "shared.txt", "upstream\n")
    git(repo, "checkout", "feature")
    assert git(repo, "merge", "--no-ff", "main", check=False).returncode != 0
    head = commit(repo, "shared.txt", "resolved\n")
    tree = git(repo, "rev-parse", "HEAD^{tree}").stdout

    assert git(repo, "rebase", base, check=False).returncode != 0
    git(repo, "rebase", "--abort")
    result = prepare(repo, base)
    assert result.returncode == 0, result.stderr
    assert git(repo, "rev-parse", "HEAD").stdout.strip() == head
    assert git(repo, "rev-parse", "HEAD^{tree}").stdout == tree
    assert (repo / "shared.txt").read_text() == "resolved\n"


def test_merges_a_branch_that_does_not_contain_the_base(repo):
    git(repo, "checkout", "-b", "feature")
    old_head = commit(repo, "feature.txt", "feature\n")
    git(repo, "checkout", "main")
    base = commit(repo, "upstream.txt", "upstream\n")
    git(repo, "checkout", "feature")
    result = prepare(repo, base)
    assert result.returncode == 0, result.stderr
    assert git(repo, "rev-parse", "HEAD").stdout.strip() != old_head
    git(repo, "merge-base", "--is-ancestor", old_head, "HEAD")
    git(repo, "merge-base", "--is-ancestor", base, "HEAD")
    assert (repo / "feature.txt").read_text() == "feature\n"
    assert (repo / "upstream.txt").read_text() == "upstream\n"


def test_preserves_resolutions_when_base_advances_after_an_earlier_merge(repo):
    git(repo, "checkout", "-b", "feature")
    commit(repo, "shared.txt", "feature\n")
    git(repo, "checkout", "main")
    commit(repo, "shared.txt", "upstream\n")
    git(repo, "checkout", "feature")
    assert git(repo, "merge", "--no-ff", "main", check=False).returncode != 0
    resolved = commit(repo, "shared.txt", "resolved\n")
    git(repo, "checkout", "main")
    base = commit(repo, "later.txt", "later upstream\n")
    git(repo, "checkout", "feature")

    result = prepare(repo, base)
    assert result.returncode == 0, result.stderr
    git(repo, "merge-base", "--is-ancestor", resolved, "HEAD")
    git(repo, "merge-base", "--is-ancestor", base, "HEAD")
    assert (repo / "shared.txt").read_text() == "resolved\n"
    assert (repo / "later.txt").read_text() == "later upstream\n"


def test_unresolved_merge_conflict_still_fails(repo):
    git(repo, "checkout", "-b", "feature")
    commit(repo, "shared.txt", "feature\n")
    git(repo, "checkout", "main")
    base = commit(repo, "shared.txt", "upstream\n")
    git(repo, "checkout", "feature")
    result = prepare(repo, base)
    assert result.returncode != 0
    assert git(repo, "ls-files", "--unmerged").stdout


def test_missing_base_fails_without_changing_source(repo):
    head = git(repo, "rev-parse", "HEAD").stdout
    result = prepare(repo, "0" * 40)
    assert result.returncode != 0
    assert git(repo, "rev-parse", "HEAD").stdout == head
    assert not git(repo, "status", "--porcelain").stdout
