"""HTTP client for the FastAPI delivery delay risk scoring service."""

import os
from typing import Any, Optional

import httpx

DEFAULT_API_URL = "http://127.0.0.1:8000"
API_URL = os.getenv("API_URL", DEFAULT_API_URL).rstrip("/")
DEFAULT_TIMEOUT = 10.0


class ApiUnreachable(Exception):
    """Raised when the scoring API cannot be reached."""


class ApiError(Exception):
    """Raised when the scoring API returns a non-success HTTP response."""

    def __init__(self, status: int, problems: list[str]):
        self.status = int(status)
        self.problems = list(problems)
        summary = "; ".join(self.problems) if self.problems else f"HTTP {self.status}"
        super().__init__(summary)


def _resolve_base_url(base_url: Optional[str]) -> str:
    if base_url is not None:
        return base_url.rstrip("/")
    return os.getenv("API_URL", API_URL).rstrip("/")


def _format_validation_item(item: Any) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        loc = item.get("loc") or []
        field_parts = [str(part) for part in loc if part != "body"]
        field = ".".join(field_parts)
        msg = str(item.get("msg", "Invalid value"))
        return f"{field}: {msg}" if field else msg
    return str(item)


def _extract_problems(response: httpx.Response) -> list[str]:
    try:
        body = response.json()
    except ValueError:
        text = response.text.strip()
        return [text] if text else [f"Request failed with status {response.status_code}."]

    detail = body.get("detail") if isinstance(body, dict) else body
    if isinstance(detail, list) and detail:
        return [_format_validation_item(item) for item in detail]
    if isinstance(detail, str) and detail.strip():
        return [detail.strip()]
    return [f"Request failed with status {response.status_code}."]


def _request(
    method: str,
    path: str,
    *,
    json_body: Optional[dict[str, Any]] = None,
    base_url: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT,
    transport: Optional[httpx.BaseTransport] = None,
) -> dict[str, Any]:
    url = _resolve_base_url(base_url)
    try:
        with httpx.Client(base_url=url, timeout=timeout, transport=transport) as client:
            response = client.request(method, path, json=json_body)
    except httpx.RequestError as exc:
        raise ApiUnreachable(f"Could not reach API at {url}: {exc}") from exc

    if response.status_code >= 400:
        raise ApiError(response.status_code, _extract_problems(response))

    return response.json()


def get_health(
    *,
    base_url: Optional[str] = None,
    timeout: float = 5.0,
    transport: Optional[httpx.BaseTransport] = None,
) -> dict[str, Any]:
    """Call ``GET /health`` and return the parsed JSON body."""
    return _request("GET", "/health", base_url=base_url, timeout=timeout, transport=transport)


def get_meta(
    *,
    base_url: Optional[str] = None,
    timeout: float = 5.0,
    transport: Optional[httpx.BaseTransport] = None,
) -> dict[str, Any]:
    """Call ``GET /meta`` and return options, ranges, cutoffs and note."""
    return _request("GET", "/meta", base_url=base_url, timeout=timeout, transport=transport)


def predict_stage1(
    order: dict[str, Any],
    *,
    base_url: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT,
    transport: Optional[httpx.BaseTransport] = None,
) -> dict[str, Any]:
    """Call ``POST /predict`` with Stage 1 order details."""
    return _request(
        "POST",
        "/predict",
        json_body=order,
        base_url=base_url,
        timeout=timeout,
        transport=transport,
    )


def predict_stage2(
    order: dict[str, Any],
    *,
    base_url: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT,
    transport: Optional[httpx.BaseTransport] = None,
) -> dict[str, Any]:
    """Call ``POST /predict/stage2`` with Stage 1 fields plus handoff delays."""
    return _request(
        "POST",
        "/predict/stage2",
        json_body=order,
        base_url=base_url,
        timeout=timeout,
        transport=transport,
    )
