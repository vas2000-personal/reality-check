"""deploy/deploy.sh, run against stub binaries: what it does as root."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

from reality_api.config import API_ROOT

SCRIPT = API_ROOT.parent / "deploy" / "deploy.sh"

pytestmark = pytest.mark.skipif(
    not SCRIPT.exists() or shutil.which("bash") is None or shutil.which("git") is None,
    reason="deploy/ or bash/git not available",
)

STUB = """#!/usr/bin/env bash
echo "$(basename "$0") $*" >> "$STUB_LOG"
"""


def _run(tmp_path: Path, site: Path) -> tuple[subprocess.CompletedProcess, list[str]]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # Every external command the script runs, recorded instead of executed.
    for name in ("sudo", "docker", "npm", "curl", "nice"):
        p = bin_dir / name
        p.write_text(STUB)
        p.chmod(p.stat().st_mode | stat.S_IEXEC)
    # `nice -n 10 cmd ...` must still run cmd (a stub) so npm/docker get logged.
    (bin_dir / "nice").write_text(STUB + 'shift 2; exec "$@"\n')
    log = tmp_path / "calls.log"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "STUB_LOG": str(log),
        "RC_SERVICE_DIR": str(tmp_path / "svc"),
        "RC_SITE_DIR": str(site),
        "HOME": str(tmp_path),
    }
    proc = subprocess.run(
        ["bash", str(SCRIPT)], env=env, capture_output=True, text=True, timeout=60
    )
    calls = log.read_text().splitlines() if log.exists() else []
    return proc, calls


def test_root_changes_stay_inside_the_site_dir(tmp_path: Path) -> None:
    # RC_SITE_DIR can point anywhere. Recursive chown/chmod must never reach its
    # parent: with RC_SITE_DIR=$HOME/site that parent is the home directory.
    site = tmp_path / "home" / "site"
    proc, calls = _run(tmp_path, site)
    assert proc.returncode == 0, proc.stderr
    recursive = [c for c in calls if c.startswith("sudo ch") and " -R " in f" {c} "]
    assert recursive, calls
    for call in recursive:
        assert call.split()[-1] == str(site), call


def test_shallow_site_dir_is_refused(tmp_path: Path) -> None:
    proc, calls = _run(tmp_path, Path("/site"))
    assert proc.returncode != 0
    assert not [c for c in calls if c.startswith("sudo")], calls
