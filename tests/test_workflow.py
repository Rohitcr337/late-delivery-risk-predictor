"""Checks for the CI workflow file (YAML parse if PyYAML is available)."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "tests.yml"


def _text():
    return WORKFLOW.read_text(encoding="utf-8")


def _workflow():
    try:
        import yaml
    except ImportError:
        return None
    return yaml.safe_load(_text())


def test_workflow_triggers_and_permissions():
    data = _workflow()
    text = _text()
    if data is not None:
        on = data.get("on") or data.get(True)  # YAML 1.1 parses `on` as True
        assert set(on) >= {"push", "pull_request"}
        assert data["permissions"] == {"contents": "read"}
    else:
        assert "push:" in text and "pull_request:" in text
        assert "contents: read" in text


def test_workflow_python_version_and_pytest_step():
    data = _workflow()
    if data is not None:
        job = data["jobs"]["pytest"]
        assert job["runs-on"] == "ubuntu-latest"
        assert job["timeout-minutes"] == 20
        steps = job["steps"]
        setup = next(s for s in steps if s.get("uses", "").startswith("actions/setup-python"))
        assert setup["with"]["python-version"] == "3.12"
        runs = [s.get("run", "") for s in steps]
        assert any("pip install -r requirements.txt" in r for r in runs)
        assert any("python -m pytest" in r for r in runs)
    else:
        text = _text()
        assert 'python-version: "3.12"' in text or "python-version: '3.12'" in text
        assert "python-version: 3.12" in text
        assert "pip install -r requirements.txt" in text
        assert "python -m pytest" in text
        assert "ubuntu-latest" in text
        assert "timeout-minutes: 20" in text


def test_workflow_has_no_secrets_or_deploy():
    text = _text()
    lowered = text.lower()
    for banned in ("secrets.", "secret", "deploy", "upload-artifact", "environment:"):
        assert banned not in lowered, f"workflow references {banned}"
