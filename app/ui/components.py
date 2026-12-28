"""Pure HTML component builders for the dashboard UI."""

import html
from typing import Iterable

from src.config import APP_NAME, APP_TAGLINE

_RISK_ICONS = {
    "Low": (
        '<svg viewBox="0 0 16 16" fill="none" aria-hidden="true">'
        '<circle cx="8" cy="8" r="6" stroke="currentColor" stroke-width="1.6"/>'
        '<path d="M5.2 8.2L7.1 10.1L10.8 6.2" stroke="currentColor" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>'
        "</svg>"
    ),
    "Medium": (
        '<svg viewBox="0 0 16 16" fill="none" aria-hidden="true">'
        '<circle cx="8" cy="8" r="6" stroke="currentColor" stroke-width="1.6"/>'
        '<path d="M8 4.8V8.4M8 10.8V11.1" stroke="currentColor" '
        'stroke-width="1.6" stroke-linecap="round"/>'
        "</svg>"
    ),
    "High": (
        '<svg viewBox="0 0 16 16" fill="none" aria-hidden="true">'
        '<path d="M8 2.4L14 13H2L8 2.4Z" stroke="currentColor" '
        'stroke-width="1.5" stroke-linejoin="round"/>'
        '<path d="M8 6.3V9.3M8 11.2V11.4" stroke="currentColor" '
        'stroke-width="1.5" stroke-linecap="round"/>'
        "</svg>"
    ),
}

_NEUTRAL_CHIP_ICON = (
    '<svg viewBox="0 0 16 16" fill="none" aria-hidden="true">'
    '<circle cx="8" cy="8" r="5" stroke="currentColor" stroke-width="1.5"/>'
    "</svg>"
)

_ARROW_UP_SVG = (
    '<svg viewBox="0 0 16 16" fill="none" aria-hidden="true">'
    '<path d="M8 12.5V3.5M8 3.5L4.5 7M8 3.5L11.5 7" stroke="currentColor" '
    'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
)

_ARROW_DOWN_SVG = (
    '<svg viewBox="0 0 16 16" fill="none" aria-hidden="true">'
    '<path d="M8 3.5V12.5M8 12.5L4.5 9M8 12.5L11.5 9" stroke="currentColor" '
    'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
)

_DOT_SVG = (
    '<svg viewBox="0 0 16 16" fill="none" aria-hidden="true">'
    '<circle cx="8" cy="8" r="3" fill="currentColor"/>'
    "</svg>"
)

_PROB_SCALE_MAX = 0.60


def logo_svg() -> str:
    """Return the inline SVG logo mark (rounded square with route/pulse line)."""
    return (
        '<svg class="dr-brand-logo" viewBox="0 0 32 32" fill="none" '
        'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        '<rect x="1" y="1" width="30" height="30" rx="8" '
        'fill="var(--dr-accent)" fill-opacity="0.12" '
        'stroke="var(--dr-accent)" stroke-width="1.5"/>'
        '<path d="M6 19H11L14 11L18 22L21 15H26" stroke="var(--dr-accent)" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
        "</svg>"
    )


def brand_bar(name: str = APP_NAME, tagline: str = APP_TAGLINE) -> str:
    """Return the top-left brand mark, name and muted tagline."""
    label = html.escape(f"{name}: {tagline}")
    return (
        f'<div class="dr-brand" role="img" aria-label="{label}">'
        f"{logo_svg()}"
        '<span class="dr-brand-texts" aria-hidden="true">'
        f'<span class="dr-brand-text">{html.escape(str(name))}</span>'
        f'<span class="dr-brand-tag">{html.escape(str(tagline))}</span>'
        "</span>"
        "</div>"
    )


def risk_chip(label: str) -> str:
    """Return a tinted risk chip containing both an inline SVG icon and text."""
    text = str(label)
    if text == "Low":
        variant = "dr-chip-low"
        icon = _RISK_ICONS["Low"]
    elif text == "Medium":
        variant = "dr-chip-medium"
        icon = _RISK_ICONS["Medium"]
    elif text == "High":
        variant = "dr-chip-high"
        icon = _RISK_ICONS["High"]
    else:
        variant = "dr-chip-neutral"
        icon = _NEUTRAL_CHIP_ICON
    return f'<span class="dr-chip {variant}">{icon}<span>{html.escape(text)}</span></span>'


def _clamp_pct(value: float, max_scale: float = _PROB_SCALE_MAX) -> float:
    if max_scale <= 0:
        return 0.0
    return max(0.0, min(100.0, (float(value) / max_scale) * 100.0))


def prob_bar(
    probability: float,
    medium_cutoff: float,
    high_cutoff: float,
    max_scale: float = _PROB_SCALE_MAX,
) -> str:
    """Return a horizontal probability bar on a 0 to 60% scale with cutoff markers."""
    prob = max(0.0, float(probability))
    fill_pct = _clamp_pct(prob, max_scale)
    med_pct = _clamp_pct(medium_cutoff, max_scale)
    high_pct = _clamp_pct(high_cutoff, max_scale)
    capped_label = f"{int(round(max_scale * 100))}%+"
    value_text = f"{prob * 100:.1f}%"
    if prob > max_scale:
        aria_text = f"{value_text} (above {capped_label} scale)"
    else:
        aria_text = value_text
    med_label = f"Med {medium_cutoff * 100:.1f}%"
    high_label = f"High {high_cutoff * 100:.1f}%"
    return (
        '<div class="dr-prob-bar-wrap">'
        f'<div class="dr-prob-track" role="meter" aria-valuemin="0" '
        f'aria-valuemax="{max_scale * 100:.0f}" '
        f'aria-valuenow="{min(prob, max_scale) * 100:.1f}" '
        f'aria-valuetext="{html.escape(aria_text)}">'
        f'<div class="dr-prob-fill" style="width: {fill_pct:.2f}%"></div>'
        f'<div class="dr-prob-marker" style="left: {med_pct:.2f}%" '
        f'title="{html.escape(med_label)}" aria-label="{html.escape(med_label)}"></div>'
        f'<div class="dr-prob-marker" style="left: {high_pct:.2f}%" '
        f'title="{html.escape(high_label)}" aria-label="{html.escape(high_label)}"></div>'
        "</div>"
        '<div class="dr-prob-scale">'
        "<span>0%</span>"
        f"<span>{html.escape(med_label)} / {html.escape(high_label)}</span>"
        f"<span>{html.escape(capped_label)}</span>"
        "</div>"
        "</div>"
    )


def _parse_reason(raw: str) -> tuple[str, str, str]:
    """Return ``(direction, display_text, dir_label)`` from a raw reason string."""
    text = str(raw).strip()
    lower = text.lower()
    if lower.endswith("(raises risk)"):
        return "up", text[: -len("(raises risk)")].strip(), "raises risk"
    if lower.endswith("(lowers risk)"):
        return "down", text[: -len("(lowers risk)")].strip(), "lowers risk"
    return "neutral", text, ""


def reason_list(reasons: Iterable[str]) -> str:
    """Return an HTML list of escaped reason items with directional arrows."""
    items = []
    for raw in reasons:
        direction, text, dir_label = _parse_reason(raw)
        if direction == "up":
            icon_cls = "dr-reason-up"
            icon_svg = _ARROW_UP_SVG
        elif direction == "down":
            icon_cls = "dr-reason-down"
            icon_svg = _ARROW_DOWN_SVG
        else:
            icon_cls = "dr-reason-neutral"
            icon_svg = _DOT_SVG
        dir_html = (
            f'<span class="dr-reason-dir">{html.escape(dir_label)}</span>'
            if dir_label
            else ""
        )
        items.append(
            '<li class="dr-reason-item">'
            f'<span class="dr-reason-icon {icon_cls}" aria-hidden="true">{icon_svg}</span>'
            f"<span>{html.escape(text)}</span>"
            f"{dir_html}"
            "</li>"
        )
    if not items:
        return '<p class="dr-empty">No reasons returned.</p>'
    return f'<ul class="dr-reason-list">{"".join(items)}</ul>'


def stat_card(label: str, value: str, caption: str = "") -> str:
    """Return a compact summary metric card."""
    cap_html = (
        f'<p class="dr-stat-caption">{html.escape(str(caption))}</p>'
        if caption
        else ""
    )
    return (
        '<div class="dr-stat-card">'
        f'<p class="dr-stat-label">{html.escape(str(label))}</p>'
        f'<p class="dr-stat-value">{html.escape(str(value))}</p>'
        f"{cap_html}"
        "</div>"
    )


def card(inner_html: str, extra_class: str = "") -> str:
    """Wrap trusted component HTML in a styled card container."""
    cls = "dr-card" if not extra_class else f"dr-card {html.escape(extra_class)}"
    return f'<div class="{cls}">{inner_html}</div>'


def _extract_cutoffs(cutoffs: dict | tuple | list) -> tuple[float, float]:
    if isinstance(cutoffs, dict):
        return float(cutoffs["medium"]), float(cutoffs["high"])
    return float(cutoffs[0]), float(cutoffs[1])


def result_card(
    stage_title: str,
    subtitle: str,
    response: dict,
    cutoffs: dict | tuple | list,
    previous_probability: float | None = None,
) -> str:
    """Return escaped HTML for a Stage 1 or Stage 2 risk assessment card."""
    prob = float(response.get("probability", 0.0))
    risk = str(response.get("risk", "Unknown"))
    reasons = response.get("reasons") or []
    med_cutoff, high_cutoff = _extract_cutoffs(cutoffs)

    delta_html = ""
    if previous_probability is not None:
        delta_pp = (prob - float(previous_probability)) * 100.0
        # Avoid "-0.0 pp"
        if abs(delta_pp) < 0.05:
            delta_pp = 0.0
            delta_cls = "dr-delta"
            delta_text = "0.0 pp vs Stage 1"
        elif delta_pp > 0:
            delta_cls = "dr-delta dr-delta-up"
            delta_text = f"+{delta_pp:.1f} pp vs Stage 1"
        else:
            delta_cls = "dr-delta dr-delta-down"
            delta_text = f"{delta_pp:.1f} pp vs Stage 1"
        delta_html = f'<span class="{delta_cls}">{html.escape(delta_text)}</span>'

    inner = (
        '<div class="dr-result-header">'
        "<div>"
        f'<p class="dr-stage-title">{html.escape(str(stage_title))}</p>'
        f'<p class="dr-stage-sub">{html.escape(str(subtitle))}</p>'
        "</div>"
        f"{risk_chip(risk)}"
        "</div>"
        '<div class="dr-prob-row">'
        f'<span class="dr-prob-value">{prob * 100:.1f}%</span>'
        f"{delta_html}"
        "</div>"
        f"{prob_bar(prob, med_cutoff, high_cutoff)}"
        '<p class="dr-reasons-title">Top reasons</p>'
        f"{reason_list(reasons)}"
    )
    return card(inner)
