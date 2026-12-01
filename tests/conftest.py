"""Settings shared by every test."""

import pytest


@pytest.fixture(autouse=True)
def audit_to_a_temporary_file(tmp_path, monkeypatch):
    """Audit lines written during a test go to a file of that test only, never to GitHub or to the
    local trail in deploy/blue-green/state (src/audit.py)."""
    monkeypatch.setenv("AUDIT_FILE", str(tmp_path / "audit_log.jsonl"))
    for var in ("AUDIT_GITHUB_TOKEN", "GITHUB_TOKEN", "AUDIT_REPO", "GITHUB_REPOSITORY"):
        monkeypatch.delenv(var, raising=False)
