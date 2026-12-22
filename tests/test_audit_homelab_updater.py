"""The updater is run by path, so its executable bit is part of the deployment."""

import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(os.name != "posix", reason="Windows checkouts have no executable bit")
def test_updater_can_be_run_the_way_the_deploy_workflow_runs_it():
    workflow = (ROOT / ".github/workflows/api-monitor.yml").read_text(encoding="utf-8")
    assert "sudo /opt/soundalike/current/deploy/homelab/update.py" in workflow
    # secure_release() gives a release file 0750 only when git checked it out executable.
    assert os.access(ROOT / "deploy/homelab/update.py", os.X_OK)
