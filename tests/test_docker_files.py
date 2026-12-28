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


def test_ui_dockerfile_runs_as_non_root_with_healthcheck():
    text = _read("Dockerfile.ui")
    assert re.search(r"^USER\s+(?!root\b)\S+", text, re.MULTILINE)
    assert "USER root" not in text
    assert "HEALTHCHECK" in text
    assert "/_stcore/health" in text
    assert "EXPOSE 8501" in text
    assert "streamlit" in text and "app/dashboard.py" in text
    assert "--server.headless" in text
    for banned in ("data", "models", "reports", ".env", "notebooks", "mlruns"):
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.upper().startswith(("COPY", "ADD")):
                assert banned not in stripped, f"{stripped} copies {banned}"


def test_requirements_ui_pinned_only():
    lines = [
        ln.strip()
        for ln in _read("requirements-ui.txt").splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    assert lines, "requirements-ui.txt is empty"
    for line in lines:
        assert re.fullmatch(r"[A-Za-z0-9_.\-]+==[A-Za-z0-9_.\-]+", line), line


def test_compose_has_both_services_with_expected_settings():
    text = _read("docker-compose.yml")
    assert re.search(r"^\s{2}api:\s*$", text, re.MULTILINE)
    assert re.search(r"^\s{2}ui:\s*$", text, re.MULTILINE)
    assert "Dockerfile.api" in text
    assert "Dockerfile.ui" in text
    assert "API_URL=http://api:8000" in text
    assert "8000:8000" in text
    assert "8501:8501" in text
    assert "service_healthy" in text
    # every bind mount is read-only and no secrets are referenced
    for mount in re.findall(r"-\s+(\./[^\s:]+):(/[^\s:]+)(:[a-z]+)?", text):
        src, _dst, mode = mount
        assert mode == ":ro", f"mount {src} is not read-only"
    for banned in (".env", "secret", "BUILD_BRIEF", "TODO.md", "LEARNING_NOTES"):
        assert banned not in text
