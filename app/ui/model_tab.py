"""Model tab: read-only summary view backed strictly by reports/model_summary.json."""

import html
import json
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from app.ui.components import card, stat_card
from src.config import SUMMARY_PATH

FULL_TITLE = "Two-Stage Delivery Delay Risk Scoring System"
ONE_SENTENCE = (
    "Evaluated on a strictly later time-based split to compare purchase-time "
    "and post-handoff risk scoring."
)
_MONTH_SHORT = [
    "",
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
]


def load_summary(path: Path | str = SUMMARY_PATH) -> dict[str, Any] | None:
    """Return parsed summary JSON, or ``None`` if the file does not exist."""
    p = Path(path)
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _fmt_pct(value: float) -> str:
    return f"{float(value) * 100.0:.1f}%"


def _fmt_auc(value: float) -> str:
    return f"{float(value):.3f}"


def _fmt_lift(value: float) -> str:
    return f"{float(value):.2f}x"


def _fmt_brier(value: float) -> str:
    return f"{float(value):.4f}"


def render_model_table_html(models: list[dict[str, Any]]) -> str:
    """Render the validation/test comparison table with test columns emphasised."""
    body: list[str] = []
    for row in models:
        label = html.escape(str(row["label"]))
        v = row["valid"]
        t = row["test"]
        body.append(
            "<tr>"
            f"<td>{label}</td>"
            f"<td>{html.escape(_fmt_pct(v['base_rate']))}</td>"
            f"<td>{html.escape(_fmt_auc(v['pr_auc']))}</td>"
            f"<td>{html.escape(_fmt_lift(v['lift']))}</td>"
            f"<td>{html.escape(_fmt_auc(v['roc_auc']))}</td>"
            f"<td><strong>{html.escape(_fmt_pct(t['base_rate']))}</strong></td>"
            f"<td><strong>{html.escape(_fmt_auc(t['pr_auc']))}</strong></td>"
            f"<td><strong>{html.escape(_fmt_lift(t['lift']))}</strong></td>"
            f"<td><strong>{html.escape(_fmt_auc(t['roc_auc']))}</strong></td>"
            "</tr>"
        )
    inner = (
        '<div class="dr-table-scroll">'
        '<table class="dr-table" aria-label="Model validation and test comparison">'
        "<caption>Validation and held-out test metrics (test columns in bold)</caption>"
        "<thead><tr>"
        '<th scope="col">Model</th>'
        '<th scope="col">Val base</th>'
        '<th scope="col">Val PR-AUC</th>'
        '<th scope="col">Val lift</th>'
        '<th scope="col">Val ROC-AUC</th>'
        '<th scope="col">Test base</th>'
        '<th scope="col">Test PR-AUC</th>'
        '<th scope="col">Test lift</th>'
        '<th scope="col">Test ROC-AUC</th>'
        "</tr></thead>"
        f'<tbody>{"".join(body)}</tbody>'
        "</table>"
        "</div>"
    )
    return card(inner)


def _calibration_table_rows(
    calibration: dict[str, dict[str, Any]],
    *,
    include_rows: bool,
) -> str:
    rows: list[str] = []
    for stage in ("1", "2"):
        c = calibration.get(stage)
        if not c:
            continue
        method = html.escape(str(c.get("method", "unknown")))
        cells = [
            f"<td>Stage {html.escape(stage)} ({method})</td>",
        ]
        if include_rows:
            cells.append(f"<td>{int(c.get('n_rows', 0)):,}</td>")
        cells += [
            f"<td>{html.escape(_fmt_brier(c['brier_before']))}</td>",
            f"<td>{html.escape(_fmt_brier(c['brier_after']))}</td>",
            f"<td>{html.escape(_fmt_brier(c['ece_before']))}</td>",
            f"<td>{html.escape(_fmt_brier(c['ece_after']))}</td>",
            "</tr>",
        ]
        rows.append("<tr>" + "".join(cells))
    return "".join(rows)


def render_calibration_html(calibration: dict[str, dict[str, Any]]) -> str:
    """Render holdout calibration headline plus a separate in-sample table."""
    rows = _calibration_table_rows(calibration, include_rows=True)
    in_sample_rows: list[str] = []
    for stage in ("1", "2"):
        c = calibration.get(stage)
        ins = c.get("in_sample") if c else None
        if not ins:
            continue
        in_sample_rows.append(
            "<tr>"
            f"<td>Stage {html.escape(stage)}</td>"
            f"<td>{html.escape(_fmt_brier(ins['brier_before']))}</td>"
            f"<td>{html.escape(_fmt_brier(ins['brier_after']))}</td>"
            f"<td>{html.escape(_fmt_brier(ins['ece_before']))}</td>"
            f"<td>{html.escape(_fmt_brier(ins['ece_after']))}</td>"
            "</tr>"
        )
    inner = (
        '<div class="dr-table-scroll">'
        '<table class="dr-table" aria-label="Calibration before and after on the holdout slice">'
        "<caption>Measured on a later holdout slice of the validation part</caption>"
        "<thead><tr>"
        '<th scope="col">Stage</th>'
        '<th scope="col">Rows</th>'
        '<th scope="col">Brier before</th>'
        '<th scope="col">Brier after</th>'
        '<th scope="col">ECE before</th>'
        '<th scope="col">ECE after</th>'
        "</tr></thead>"
        f'<tbody>{rows}</tbody>'
        "</table>"
        "</div>"
    )
    if in_sample_rows:
        inner += (
            '<div class="dr-table-scroll">'
            '<table class="dr-table" aria-label="In-sample calibration on all validation">'
            "<caption>In-sample on all validation (calibrator refit on every validation row)</caption>"
            "<thead><tr>"
            '<th scope="col">Stage</th>'
            '<th scope="col">Brier before</th>'
            '<th scope="col">Brier after</th>'
            '<th scope="col">ECE before</th>'
            '<th scope="col">ECE after</th>'
            "</tr></thead>"
            f'<tbody>{"".join(in_sample_rows)}</tbody>'
            "</table>"
            "</div>"
        )
    inner += (
        '<p class="dr-api-note">The headline table is measured on a later holdout '
        "slice of the validation part; the second table is in-sample on all "
        "validation and is shown for reference only. Brier score and calibration "
        "error can move differently under period shift.</p>"
    )
    return card(inner)


def render_band_cutoffs_html(bands: dict[str, dict[str, Any]], costs: dict[str, Any]) -> str:
    """Render read-only risk-band cutoff bars on a 0 to 60% scale."""
    max_scale = 0.60
    parts: list[str] = []
    for stage, label in (("1", "Stage 1 — At purchase"), ("2", "Stage 2 — After carrier handoff")):
        b = bands.get(stage)
        if not b:
            continue
        med = float(b["medium_cutoff"])
        high = float(b["high_cutoff"])
        med_pct_pos = max(0.0, min(100.0, (med / max_scale) * 100.0))
        high_pct_pos = max(0.0, min(100.0, (high / max_scale) * 100.0))
        med_label = html.escape(_fmt_pct(med))
        high_label = html.escape(_fmt_pct(high))
        parts.append(
            f'<p class="dr-stage-title">{html.escape(label)}</p>'
            f'<p class="dr-stage-sub">Medium cutoff: {med_label} &middot; High cutoff: {high_label}</p>'
            '<div class="dr-prob-bar-wrap">'
            '<div class="dr-prob-track" role="img" '
            f'aria-label="Cutoffs at {med_label} and {high_label}">'
            f'<div class="dr-prob-fill" style="width: {high_pct_pos:.2f}%"></div>'
            f'<div class="dr-prob-marker" style="left: {med_pct_pos:.2f}%"></div>'
            f'<div class="dr-prob-marker" style="left: {high_pct_pos:.2f}%"></div>'
            "</div>"
            '<div class="dr-prob-scale">'
            "<span>0%</span>"
            f"<span>Med {med_label} / High {high_label}</span>"
            "<span>60%+</span>"
            "</div>"
            "</div>"
        )
    fa = float(costs.get("cost_false_alarm", 1.0))
    ml = float(costs.get("cost_missed_late", 5.0))
    parts.append(
        '<p class="dr-api-note">'
        f"Cost assumptions: {fa:.0f} per false alarm vs {ml:.0f} per missed late order "
        "(arbitrary units). Bands were set in-sample on validation data."
        "</p>"
    )
    return card("".join(parts))


def render_limits_html(limits: list[str]) -> str:
    """Render escaped plain-language limits list inside a card."""
    items = "".join(f"<li>{html.escape(str(item))}</li>" for item in limits)
    return card(f"<h3>Limits</h3><ul>{items}</ul>")


def _configure_chart(chart: alt.Chart, palette: dict[str, str]) -> alt.Chart:
    return (
        chart.properties(background=palette["surface"])
        .configure_view(stroke=palette["border_subtle"], fill=palette["surface"])
        .configure_axis(
            labelColor=palette["chart_axis"],
            titleColor=palette["text_muted"],
            gridColor=palette["chart_grid"],
            domainColor=palette["border_subtle"],
            tickColor=palette["border_subtle"],
        )
        .configure_legend(
            labelColor=palette["text"],
            titleColor=palette["text_muted"],
        )
        .configure_title(color=palette["text"])
    )


def build_monthly_lift_chart(
    monthly_lift: list[dict[str, Any]],
    palette: dict[str, str],
) -> alt.Chart:
    """Build the Altair chart of lift by test month for both LightGBM stages."""
    df = pd.DataFrame(monthly_lift)
    chart = (
        alt.Chart(df)
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x=alt.X("month:N", title="Test month"),
            y=alt.Y("lift:Q", title="PR-AUC lift over base rate"),
            color=alt.Color(
                "stage:N",
                title="Model stage",
                scale=alt.Scale(
                    domain=["Stage 1", "Stage 2"],
                    range=[palette["chart_series_1"], palette["chart_series_2"]],
                ),
            ),
            tooltip=[
                alt.Tooltip("month:N", title="Month"),
                alt.Tooltip("stage:N", title="Stage"),
                alt.Tooltip("lift:Q", title="Lift", format=".2f"),
                alt.Tooltip("pr_auc:Q", title="PR-AUC", format=".3f"),
                alt.Tooltip("base_rate:Q", title="Base rate", format=".1%"),
            ],
        )
        .properties(height=280)
    )
    return _configure_chart(chart, palette)


def build_month_rate_chart(
    by_month: list[dict[str, Any]],
    palette: dict[str, str],
) -> alt.Chart:
    """Build descriptive late-rate-by-purchase-month bar chart."""
    df = pd.DataFrame(by_month)
    df["month_label"] = df["month"].map(
        lambda m: _MONTH_SHORT[int(m)] if 1 <= int(m) <= 12 else str(m)
    )
    chart = (
        alt.Chart(df)
        .mark_bar(color=palette["chart_series_1"], cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("month_label:N", sort=list(_MONTH_SHORT[1:]), title="Purchase month"),
            y=alt.Y("late_rate:Q", title="Late rate", axis=alt.Axis(format=".0%")),
            tooltip=[
                alt.Tooltip("month_label:N", title="Month"),
                alt.Tooltip("late_rate:Q", title="Late rate", format=".1%"),
                alt.Tooltip("orders:Q", title="Orders", format=","),
            ],
        )
        .properties(height=240)
    )
    return _configure_chart(chart, palette)


def build_state_rate_chart(
    by_state: list[dict[str, Any]],
    palette: dict[str, str],
) -> alt.Chart:
    """Build descriptive late-rate-by-customer-state bar chart."""
    df = pd.DataFrame(by_state)
    chart = (
        alt.Chart(df)
        .mark_bar(color=palette["chart_series_2"], cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("state:N", sort="-y", title="Customer state"),
            y=alt.Y("late_rate:Q", title="Late rate", axis=alt.Axis(format=".0%")),
            tooltip=[
                alt.Tooltip("state:N", title="State"),
                alt.Tooltip("late_rate:Q", title="Late rate", format=".1%"),
                alt.Tooltip("orders:Q", title="Orders", format=","),
            ],
        )
        .properties(height=260)
    )
    return _configure_chart(chart, palette)


def render_model_tab(
    palette: dict[str, str],
    summary_path: Path | str | None = None,
) -> None:
    """Render the Model tab strictly from ``reports/model_summary.json``."""
    path = SUMMARY_PATH if summary_path is None else summary_path
    summary = load_summary(path)
    if summary is None:
        st.markdown("<h2>Model</h2>", unsafe_allow_html=True)
        st.markdown(
            card(
                "<h3>Model summary file missing</h3>"
                f'<p class="dr-empty">Expected file: <code>{html.escape(str(path))}</code>. '
                "Generate it without re-scoring the test set by running:</p>"
                '<div class="dr-code">python -m src.summary</div>'
            ),
            unsafe_allow_html=True,
        )
        return

    st.markdown(f"<h1>{html.escape(FULL_TITLE)}</h1>", unsafe_allow_html=True)
    st.markdown(f'<p class="dr-empty">{html.escape(ONE_SENTENCE)}</p>', unsafe_allow_html=True)

    st.markdown("<h3>Model comparison</h3>", unsafe_allow_html=True)
    st.markdown(render_model_table_html(summary.get("models", [])), unsafe_allow_html=True)

    monthly_lift = summary.get("monthly_lift", [])
    if monthly_lift:
        st.markdown("<h3>Lift by test month</h3>", unsafe_allow_html=True)
        chart = build_monthly_lift_chart(monthly_lift, palette)
        st.altair_chart(chart, theme=None, width="stretch")

    col_cal, col_bands = st.columns(2, gap="large")
    with col_cal:
        st.markdown("<h3>Calibration</h3>", unsafe_allow_html=True)
        st.markdown(
            render_calibration_html(summary.get("calibration", {})),
            unsafe_allow_html=True,
        )
    with col_bands:
        st.markdown("<h3>Risk band cutoffs</h3>", unsafe_allow_html=True)
        st.markdown(
            render_band_cutoffs_html(summary.get("bands", {}), summary.get("costs", {})),
            unsafe_allow_html=True,
        )

    st.markdown("<h3>Period shift</h3>", unsafe_allow_html=True)
    periods = summary.get("periods", {})
    p1, p2, p3 = st.columns(3)
    for col, key, title in (
        (p1, "train", "Train period"),
        (p2, "valid", "Validation period"),
        (p3, "test", "Test period"),
    ):
        p = periods.get(key)
        if not p:
            continue
        with col:
            st.markdown(
                stat_card(
                    title,
                    _fmt_pct(p["late_rate"]),
                    f"{p['first_purchase']} to {p['last_purchase']} · {p['rows']:,} orders",
                ),
                unsafe_allow_html=True,
            )
    st.markdown(
        '<p class="dr-api-note">Calibrated probabilities are expected to run high '
        "later in time when the underlying late rate drops (not checked on the test part).</p>",
        unsafe_allow_html=True,
    )

    st.markdown(render_limits_html(summary.get("limits", [])), unsafe_allow_html=True)

    desc = summary.get("descriptive", {})
    by_month = desc.get("by_month", [])
    by_state = desc.get("by_state", [])
    min_orders = desc.get("min_state_orders", 200)
    if by_month or by_state:
        st.markdown("<h3>Descriptive context</h3>", unsafe_allow_html=True)
        d1, d2 = st.columns(2, gap="large")
        with d1:
            if by_month:
                st.caption("Observed late rate by purchase month (hover for order counts).")
                st.altair_chart(build_month_rate_chart(by_month, palette), theme=None, width="stretch")
        with d2:
            if by_state:
                st.caption(
                    f"Observed late rate by customer state (states with at least {min_orders} orders)."
                )
                st.altair_chart(build_state_rate_chart(by_state, palette), theme=None, width="stretch")
