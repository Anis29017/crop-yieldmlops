"""Tests for the retrain workflow and the promoted-model release path."""

import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "retrain.yml"


def test_retrain_workflow_has_push_trigger_on_data_versions():
    """The retrain workflow must run when data/DATA_VERSIONS.csv is merged to main."""
    with open(WORKFLOW_PATH) as f:
        workflow = yaml.safe_load(f)

    # PyYAML parses the bare `on:` key as `True`, so check both spellings.
    triggers = workflow.get("on") or workflow.get(True)
    assert triggers is not None, "retrain.yml has no `on:` block"

    push = triggers.get("push")
    assert push is not None, "retrain.yml is missing the `push` trigger"
    assert "main" in push.get("branches", []), "push trigger must target main"
    assert "data/DATA_VERSIONS.csv" in push.get("paths", []), (
        "push trigger must be limited to data/DATA_VERSIONS.csv"
    )


def test_retrain_workflow_release_steps_exist():
    """The workflow must build with Dockerfile.pretrained and run the blue-green release."""
    text = WORKFLOW_PATH.read_text()
    assert "Dockerfile.pretrained" in text
    assert "src.blue_green release" in text
    assert "models/last_retrain.json" in text
    assert "ghcr.io" in text


def test_retrain_writes_last_retrain_file(tmp_path, monkeypatch):
    """retrain() must always write models/last_retrain.json, even when nothing is promoted."""
    from src import retrain as retrain_mod

    # Redirect the result file into a temp dir so the real repo is untouched.
    last_path = tmp_path / "last_retrain.json"
    monkeypatch.setattr(retrain_mod, "LAST_RETRAIN_PATH", str(last_path))

    # Exercise just the helper that the real retrain() calls.
    retrain_mod._write_last_retrain({"promoted": False, "status": "skipped_no_drift"})

    assert last_path.exists(), "last_retrain.json was not written"
    data = json.loads(last_path.read_text())
    assert data["promoted"] is False
    assert data["status"] == "skipped_no_drift"