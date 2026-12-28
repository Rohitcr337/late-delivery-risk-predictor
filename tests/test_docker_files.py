"""Plain-text checks for the Docker packaging files (no Docker needed)."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def test_api_dockerfile_never_copies_data_models_reports_or_secrets():
    text = _read("Dockerfile.api")
    for line in text.splitlines():
        stripped = line.strip()
        if not (stripped.upper().startswith("COPY") or stripped.upper().startswith("ADD")):
            continue
        for banned in ("data", "models", "reports", ".env", "notebooks", "mlruns"):
            assert banned not in stripped, f"{stripped} copies {banned}"


def test_api_dockerfile_runs_as_non_root_with_healthcheck():
    text = _read("Dockerfile.api")
    assert re.search(r"^USER\s+(?!root\b)\S+", text, re.MULTILINE)
    assert "USER root" not in text
    assert "HEALTHCHECK" in text
    assert "/health" in text
    assert "EXPOSE 8000" in text
    assert "uvicorn" in text and "app.api:app" in text


def test_dockerignore_lists_required_exclusions():
    lines = {ln.strip() for ln in _read(".dockerignore").splitlines() if ln.strip()}
    for required in (
        ".git",
        ".venv",
        "data",
        "mlruns",
        "reports",
        "models",
        "notebooks",
        "tests",
        ".env",
        "BUILD_BRIEF.md",
        "TODO.md",
        "LEARNING_NOTES.md",
        "*.csv",
        "__pycache__",
    ):
        assert required in lines, f".dockerignore missing {required}"
    assert "!sample/*.csv" in lines


def test_requirements_api_pinned_only():
    lines = [
        ln.strip()
        for ln in _read("requirements-api.txt").splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    assert lines, "requirements-api.txt is empty"
    for line in lines:
        assert re.fullmatch(r"[A-Za-z0-9_.\-]+==[A-Za-z0-9_.\-]+", line), line
