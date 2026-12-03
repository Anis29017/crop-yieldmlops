"""Tests for the retrain workflow and the promoted-model release path."""

import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "retrain.yml"


def test_retrain_workflow_has_push_trigger_on_data_versions():
    with open(WORKFLOW_PATH) as f:
        workflow = yaml.safe_load(f)
    triggers = workflow.get("on") or workflow.get(True)
    push = triggers.get("push")
    assert push is not None
    assert "main" in push.get("branches", [])
    assert "data/DATA_VERSIONS.csv" in push.get("paths", [])


def test_retrain_workflow_release_steps_exist():
    text = WORKFLOW_PATH.read_text()
    # Test the fixes requested by Anis
    assert "router/status" in text  # Finding live color
    assert "LIVE_TAG" in text       # Finding live image tag
    assert "predicted_yield_t_ha" in text # Correct API response key
    assert "retrain-${{ github.run_number }}" in text # Unique image tag
    assert "git tag -a" in text # Pushing the git tag


def test_retrain_writes_last_retrain_file(tmp_path, monkeypatch):
    from src import retrain as retrain_mod
    last_path = tmp_path / "last_retrain.json"
    monkeypatch.setattr(retrain_mod, "LAST_RETRAIN_PATH", str(last_path))
    retrain_mod._write_last_retrain({"promoted": False, "status": "skipped_no_drift"})
    assert last_path.exists()
    data = json.loads(last_path.read_text())
    assert data["promoted"] is False