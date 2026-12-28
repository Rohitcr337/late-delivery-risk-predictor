"""Queue tab: score hand-written sample orders at both stages via the API."""

import html
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import streamlit as st

from app import client as api_client
from app.examples import (
    DEFAULT_SAMPLE_PATH,
    FLOAT_FIELDS,
    INT_FIELDS,
    apply_order_values,
    load_sample_rows,
)
from app.ui.components import card, risk_chip, stat_card
from app.ui.labels import state_label

QUEUE_CAPTION = "Sample orders (hand-written), scored by the API"
BAND_OPTIONS = ("All", "High", "Medium", "Low")
SORT_OPTIONS = (
    "Stage 2 probability (high to low)",
    "Change (high to low)",
    "Order label (A to Z)",
)
MAX_WORKERS = 4

_STAGE1_KEYS = (
    "est_days",
    "n_items",
    "n_sellers",
    "total_price",
    "total_freight",
    "seller_state",
    "customer_state",
    "purchase_month",
    "purchase_weekday",
    "purchase_hour",
    "total_weight_g",
    "total_volume_cm3",
    "category",
    "mean_photos",
    "seller_city",
    "customer_city",
    "payment_type",
    "installments",
    "ship_limit_days",
)


def _format_reason_arrow(raw: Optional[str]) -> str:
    """Replace ``(raises risk)`` / ``(lowers risk)`` with a directional arrow."""
    if not raw:
        return ""
    text = str(raw).strip()
    lower = text.lower()
    if lower.endswith("(raises risk)"):
        body = text[: -len("(raises risk)")].strip()
        return f"↑ {body}"
    if lower.endswith("(lowers risk)"):
        body = text[: -len("(lowers risk)")].strip()
        return f"↓ {body}"
    return f"• {text}"


def build_payloads_from_values(values: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build exact Stage 1 and Stage 2 API payloads from parsed sample values."""
    s1: dict[str, Any] = {}
    for key in _STAGE1_KEYS:
        val = values.get(key)
        if val is None or val == "":
            continue
        if key in INT_FIELDS:
            s1[key] = int(val)
        elif key in FLOAT_FIELDS:
            s1[key] = float(val)
        else:
            s1[key] = str(val)
    s2 = dict(s1)
    if values.get("carrier_days") is not None:
        s2["carrier_days"] = float(values["carrier_days"])
    if values.get("approve_hours") is not None:
        s2["approve_hours"] = float(values["approve_hours"])
    return s1, s2


def score_orders_parallel(
    orders: list[dict[str, Any]],
    *,
    max_workers: int = MAX_WORKERS,
    predict_s1=None,
    predict_s2=None,
) -> tuple[list[dict[str, Any]], bool]:
    """Score all sample orders at Stage 1 and Stage 2 with bounded parallelism.

    Returns ``(results, all_unreachable)``. Each entry in ``results`` is either
    ``{"ok": True, "stage1": ..., "stage2": ...}`` or
    ``{"ok": False, "unreachable": bool, "problems": [str, ...]}``.
    """
    fn1 = predict_s1 or api_client.predict_stage1
    fn2 = predict_s2 or api_client.predict_stage2

    def _score_one(order: dict[str, Any]) -> dict[str, Any]:
        s1_payload, s2_payload = build_payloads_from_values(order["values"])
        try:
            r1 = fn1(s1_payload)
            r2 = fn2(s2_payload)
            return {"ok": True, "stage1": r1, "stage2": r2}
        except api_client.ApiUnreachable as exc:
            return {"ok": False, "unreachable": True, "problems": [str(exc)]}
        except api_client.ApiError as exc:
            return {"ok": False, "unreachable": False, "problems": exc.problems}

    if not orders:
        return [], False

    workers = max(1, min(int(max_workers), len(orders)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_score_one, orders))

    all_unreachable = bool(results) and all(
        not r["ok"] and r.get("unreachable") for r in results
    )
    return results, all_unreachable


def queue_rows(
    orders: list[dict[str, Any]],
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Combine sample orders and API scoring results into flat table records."""
    rows: list[dict[str, Any]] = []
    for order, res in zip(orders, results):
        vals = order["values"]
        seller_st = str(vals.get("seller_state") or "?")
        cust_st = str(vals.get("customer_state") or "?")
        category = str(vals.get("category") or "unknown")
        base = {
            "scenario": str(order["scenario"]),
            "seller_state": seller_st,
            "customer_state": cust_st,
            "route": f"{seller_st} → {cust_st}",
            "category": category,
            "values": vals,
        }
        if not res.get("ok"):
            problems = res.get("problems") or ["Scoring failed."]
            rows.append(
                dict(
                    base,
                    scored=False,
                    stage1_prob=None,
                    stage1_risk=None,
                    stage2_prob=None,
                    stage2_risk=None,
                    delta_pp=None,
                    main_reason="",
                    error="; ".join(str(p) for p in problems),
                )
            )
            continue

        r1 = res["stage1"]
        r2 = res["stage2"]
        p1 = float(r1["probability"])
        p2 = float(r2["probability"])
        reasons = r2.get("reasons") or []
        main_reason = _format_reason_arrow(reasons[0]) if reasons else ""
        rows.append(
            dict(
                base,
                scored=True,
                stage1_prob=p1,
                stage1_risk=str(r1["risk"]),
                stage2_prob=p2,
                stage2_risk=str(r2["risk"]),
                delta_pp=(p2 - p1) * 100.0,
                main_reason=main_reason,
                error=None,
            )
        )
    return rows


def queue_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute the four summary metrics strictly from the scored queue rows."""
    scored = [r for r in rows if r.get("scored")]
    high_s2 = sum(1 for r in scored if r.get("stage2_risk") == "High")
    med_s2 = sum(1 for r in scored if r.get("stage2_risk") == "Medium")
    avg_delta = (
        sum(float(r["delta_pp"]) for r in scored) / len(scored)
        if scored
        else None
    )
    return {
        "orders_scored": len(scored),
        "high_stage2": high_s2,
        "medium_stage2": med_s2,
        "avg_delta_pp": avg_delta,
    }


def filter_rows(
    rows: list[dict[str, Any]],
    query: str = "",
    band: str = "All",
) -> list[dict[str, Any]]:
    """Filter queue rows by search text (label, states, category) and Stage 2 band."""
    q = (query or "").strip().lower()
    out: list[dict[str, Any]] = []
    for r in rows:
        if band != "All":
            if not r.get("scored") or r.get("stage2_risk") != band:
                continue
        if q:
            haystack = " ".join(
                [
                    str(r.get("scenario", "")),
                    str(r.get("seller_state", "")),
                    str(r.get("customer_state", "")),
                    str(r.get("route", "")),
                    str(r.get("category", "")),
                ]
            ).lower()
            if q not in haystack:
                continue
        out.append(r)
    return out


def sort_rows(rows: list[dict[str, Any]], key: str = SORT_OPTIONS[0]) -> list[dict[str, Any]]:
    """Sort queue rows; unscored rows always appear last for numeric sorts."""
    if key == SORT_OPTIONS[1]:
        return sorted(
            rows,
            key=lambda r: (
                0 if r.get("scored") else 1,
                -(float(r["delta_pp"]) if r.get("scored") else 0.0),
                r["scenario"].lower(),
            ),
        )
    if key == SORT_OPTIONS[2]:
        return sorted(rows, key=lambda r: r["scenario"].lower())
    return sorted(
        rows,
        key=lambda r: (
            0 if r.get("scored") else 1,
            -(float(r["stage2_prob"]) if r.get("scored") else 0.0),
            r["scenario"].lower(),
        ),
    )


def _fmt_delta(delta_pp: float) -> str:
    if abs(delta_pp) < 0.05:
        return "0.0 pp"
    return f"{delta_pp:+.1f} pp"


def render_queue_table(rows: list[dict[str, Any]]) -> str:
    """Render escaped HTML table of queue rows inside a scrollable card."""
    body_parts: list[str] = []
    for r in rows:
        order_html = html.escape(r["scenario"])
        route_title = html.escape(
            f"{state_label(r.get('seller_state', ''))} to "
            f"{state_label(r.get('customer_state', ''))}"
        )
        route_cell = f'<td title="{route_title}">{html.escape(r["route"])}</td>'
        cat_html = html.escape(r["category"])
        if not r.get("scored"):
            err_html = html.escape(r.get("error") or "Scoring failed.")
            body_parts.append(
                "<tr>"
                f"<td>{order_html}</td>"
                f"{route_cell}"
                f"<td>{cat_html}</td>"
                '<td colspan="4">'
                f'<span class="dr-chip dr-chip-neutral">not scored</span> '
                f'<span class="dr-api-note">{err_html}</span>'
                "</td>"
                "</tr>"
            )
            continue

        s1_cell = f'{r["stage1_prob"] * 100:.1f}% {risk_chip(r["stage1_risk"])}'
        s2_cell = f'{r["stage2_prob"] * 100:.1f}% {risk_chip(r["stage2_risk"])}'
        delta_val = float(r["delta_pp"])
        if abs(delta_val) < 0.05:
            delta_cls = "dr-delta"
        elif delta_val > 0:
            delta_cls = "dr-delta dr-delta-up"
        else:
            delta_cls = "dr-delta dr-delta-down"
        delta_cell = f'<span class="{delta_cls}">{html.escape(_fmt_delta(delta_val))}</span>'
        reason_html = html.escape(r.get("main_reason") or "—")
        body_parts.append(
            "<tr>"
            f"<td>{order_html}</td>"
            f"{route_cell}"
            f"<td>{cat_html}</td>"
            f"<td>{s1_cell}</td>"
            f"<td>{s2_cell}</td>"
            f"<td>{delta_cell}</td>"
            f"<td>{reason_html}</td>"
            "</tr>"
        )

    table_html = (
        '<div class="dr-table-scroll">'
        '<table class="dr-table" aria-label="Sample orders queue">'
        f"<caption>{html.escape(QUEUE_CAPTION)}</caption>"
        "<thead><tr>"
        '<th scope="col">Order</th>'
        '<th scope="col">Route</th>'
        '<th scope="col">Category</th>'
        '<th scope="col">Stage 1</th>'
        '<th scope="col">Stage 2</th>'
        '<th scope="col">Change</th>'
        '<th scope="col">Main reason</th>'
        "</tr></thead>"
        f'<tbody>{"".join(body_parts)}</tbody>'
        "</table>"
        "</div>"
    )
    return card(table_html)


@st.cache_data(ttl=300, show_spinner=False)
def _score_csv_cached(csv_text: str, csv_path_str: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Score sample orders keyed by CSV content. Never caches total API failure."""
    _ = csv_text  # part of cache key
    orders = load_sample_rows(Path(csv_path_str))
    results, all_unreachable = score_orders_parallel(orders)
    if all_unreachable:
        raise api_client.ApiUnreachable("Scoring API is unreachable.")
    return orders, results


def _load_order_into_score_tab(orders: list[dict[str, Any]], selected_label: str) -> None:
    for order in orders:
        if order["scenario"] == selected_label:
            apply_order_values(order["values"], st.session_state)
            st.session_state["active_tab"] = "Score"
            st.session_state["loaded_order_notice"] = selected_label
            return


def _unreachable_html() -> str:
    return card(
        "<h3>API unreachable</h3>"
        '<p class="dr-empty">Start the FastAPI scoring service to score the sample queue:</p>'
        '<div class="dr-code">python -m uvicorn app.api:app --port 8000</div>'
        '<p class="dr-api-note">If the API runs at another address, set the '
        "API_URL environment variable before launching the dashboard.</p>"
    )


def render_queue_tab(sample_path: Path | str = DEFAULT_SAMPLE_PATH) -> None:
    """Render the Queue tab UI."""
    path = Path(sample_path)
    st.markdown("<h2>Queue</h2>", unsafe_allow_html=True)

    if not path.is_file():
        st.markdown(
            card(
                "<h3>Sample orders file missing</h3>"
                f'<p class="dr-empty">Expected file: <code>{html.escape(str(path))}</code>. '
                "Add hand-written sample orders to score them here.</p>"
            ),
            unsafe_allow_html=True,
        )
        return

    csv_text = path.read_text(encoding="utf-8")
    try:
        with st.spinner("Scoring sample orders..."):
            orders, results = _score_csv_cached(csv_text, str(path))
    except api_client.ApiUnreachable:
        st.markdown(_unreachable_html(), unsafe_allow_html=True)
        return

    if not orders:
        st.markdown(
            card(
                '<p class="dr-empty">No sample orders found in '
                f"{html.escape(str(path))}.</p>"
            ),
            unsafe_allow_html=True,
        )
        return

    rows = queue_rows(orders, results)
    summary = queue_summary(rows)
    avg_text = (
        _fmt_delta(summary["avg_delta_pp"])
        if summary["avg_delta_pp"] is not None
        else "—"
    )

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.markdown(
            stat_card("Orders scored", str(summary["orders_scored"]), "Both stages"),
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            stat_card("High at Stage 2", str(summary["high_stage2"]), "After handoff"),
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            stat_card("Medium at Stage 2", str(summary["medium_stage2"]), "After handoff"),
            unsafe_allow_html=True,
        )
    with s4:
        st.markdown(
            stat_card("Avg change", avg_text, "Stage 1 to Stage 2"),
            unsafe_allow_html=True,
        )

    c_search, c_band, c_sort, c_rescore = st.columns(
        [1.8, 1.8, 1.5, 0.8], vertical_alignment="bottom"
    )
    with c_search:
        query = st.text_input(
            "Search orders",
            placeholder="Scenario, state, or category",
            key="queue_search",
        )
    with c_band:
        band = st.radio(
            "Stage 2 band",
            options=list(BAND_OPTIONS),
            horizontal=True,
            key="queue_band",
        )
    with c_sort:
        sort_key = st.selectbox(
            "Sort by",
            options=list(SORT_OPTIONS),
            index=0,
            key="queue_sort",
        )
    with c_rescore:
        if st.button("Rescore", type="secondary", key="queue_rescore", width="stretch"):
            _score_csv_cached.clear()
            st.rerun()

    filtered = sort_rows(filter_rows(rows, query=query, band=band), key=sort_key)
    if not filtered:
        st.markdown(
            card(
                '<p class="dr-empty">No sample orders match the current search and '
                "band filter.</p>"
            ),
            unsafe_allow_html=True,
        )
    else:
        st.markdown(render_queue_table(filtered), unsafe_allow_html=True)

    st.caption(QUEUE_CAPTION)

    labels = [o["scenario"] for o in orders]
    l_sel, l_btn = st.columns([3.0, 1.2], vertical_alignment="bottom")
    with l_sel:
        chosen_label = st.selectbox(
            "Open order in Score tab",
            options=labels,
            index=0,
            key="queue_load_select",
        )
    with l_btn:
        st.button(
            "Load into Score tab",
            type="secondary",
            key="queue_load_btn",
            width="stretch",
            on_click=_load_order_into_score_tab,
            args=(orders, chosen_label),
        )
