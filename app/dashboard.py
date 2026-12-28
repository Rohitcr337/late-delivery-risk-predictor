"""Streamlit operations dashboard for ETA Guard, the two-stage delivery delay risk scorer."""

import html
import math
import sys
from pathlib import Path
from typing import Any, Optional

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from app import client as api_client
from app.examples import (
    DEFAULT_SAMPLE_PATH,
    MONTH_NAMES,
    NOT_SPECIFIED_OPTION,
    STATE_AVERAGE_OPTION,
    WEEKDAY_NAMES,
    apply_example,
    load_examples,
)
from app.ui.components import brand_bar, card, result_card
from app.ui.labels import state_label, state_options
from app.ui.model_tab import render_model_tab
from app.ui.queue_tab import render_queue_tab
from app.ui.theme import build_css, get_palette, initial_theme, next_theme
from src.config import APP_NAME

APP_TITLE = "Two-Stage Delivery Delay Risk Scoring System"
PAGE_TITLE = f"{APP_NAME} | {APP_TITLE}"
FOOTER_TEXT = (
    "Model trained offline on the Olist public dataset. "
    "Predicted risk, not live tracking."
)
SELECT_PLACEHOLDER = "Select..."
REQUIRED_CAPTION = "&#42; required"

REQUIRED_STAGE1_FIELDS = (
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
)

INT_FIELDS = {
    "n_items",
    "n_sellers",
    "installments",
    "purchase_month",
    "purchase_weekday",
    "purchase_hour",
}

FORM_FIELD_KEYS = (
    "category",
    "total_price",
    "total_freight",
    "total_weight_g",
    "total_volume_cm3",
    "n_items",
    "n_sellers",
    "seller_state",
    "seller_city",
    "customer_state",
    "customer_city",
    "est_days",
    "purchase_month",
    "purchase_weekday",
    "purchase_hour",
    "ship_limit_days",
    "payment_type",
    "installments",
)

STAGE1_SCHEMA_FIELDS = (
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

_FIELD_LABELS = {
    "est_days": "Estimated delivery days",
    "n_items": "Item count",
    "n_sellers": "Seller count",
    "total_price": "Total price",
    "total_freight": "Total freight",
    "total_weight_g": "Total weight (g)",
    "total_volume_cm3": "Total volume (cm3)",
    "seller_state": "Seller state",
    "customer_state": "Customer state",
    "purchase_month": "Purchase month",
    "purchase_weekday": "Purchase weekday",
    "purchase_hour": "Purchase hour",
    "ship_limit_days": "Shipping limit days",
    "installments": "Installments",
    "carrier_days": "Days to carrier handoff",
    "approve_hours": "Hours to approval",
}


def _widget_key(field: str) -> str:
    return f"score_{field}"


def _get_context_theme():
    """Safely read ``st.context.theme`` if available."""
    ctx = getattr(st, "context", None)
    return getattr(ctx, "theme", None) if ctx is not None else None


def _ensure_theme() -> str:
    if "theme" not in st.session_state:
        st.session_state["theme"] = initial_theme(_get_context_theme())
    return st.session_state["theme"]


def _toggle_theme() -> None:
    current = st.session_state.get("theme", "light")
    st.session_state["theme"] = next_theme(current)


@st.cache_data(ttl=60, show_spinner=False)
def _load_meta_cached() -> dict[str, Any]:
    return api_client.get_meta()


def _reset_form() -> None:
    for field in FORM_FIELD_KEYS:
        key = _widget_key(field)
        if key in st.session_state:
            del st.session_state[key]
    for extra_key in ("stage2_toggle", "stage2_carrier_days", "stage2_approve_hours"):
        if extra_key in st.session_state:
            del st.session_state[extra_key]
    st.session_state["score_submitted"] = False
    st.session_state["stage1_result"] = None
    st.session_state["stage1_error"] = None
    st.session_state["stage1_payload"] = None
    st.session_state["stage2_result"] = None
    st.session_state["stage2_error"] = None
    st.session_state["stage2_payload"] = None


def _validation_summary(errors: dict[str, str]) -> str:
    """Return a plain-language summary next to the Score order button."""
    if not errors:
        return ""
    missing = [f for f in REQUIRED_STAGE1_FIELDS if f in errors and errors[f].endswith("is required.")]
    first_field = next(iter(errors))
    first_label = _FIELD_LABELS.get(first_field, first_field)
    if missing:
        n = len(missing)
        noun = "field" if n == 1 else "fields"
        return f"Complete {n} required {noun} to score this order (first: {first_label})."
    n = len(errors)
    noun = "issue" if n == 1 else "issues"
    return f"Fix {n} validation {noun} to score this order (first: {first_label})."


def _field_error(message: Optional[str]) -> None:
    if message:
        st.markdown(
            f'<p class="dr-field-error" role="alert">{html.escape(message)}</p>',
            unsafe_allow_html=True,
        )


def _range_bounds(
    ranges: dict[str, dict[str, float]],
    field: str,
    *,
    is_int: bool = False,
    fallback_min: float = 0.0,
) -> tuple[Any, Optional[Any]]:
    bounds = ranges.get(field)
    if not bounds:
        return (int(fallback_min) if is_int else float(fallback_min)), None
    lo = max(fallback_min, float(bounds["min"]))
    hi = float(bounds["max"])
    if is_int:
        return int(math.floor(lo)), int(math.ceil(hi))
    return lo, hi


def validate_stage1_values(
    values: dict[str, Any], ranges: dict[str, dict[str, float]]
) -> dict[str, str]:
    """Return ``{field_name: plain_language_error}`` for invalid form values."""
    errors: dict[str, str] = {}
    for field in REQUIRED_STAGE1_FIELDS:
        val = values.get(field)
        if val is None or val == "":
            errors[field] = f"{_FIELD_LABELS[field]} is required."

    for field, bounds in ranges.items():
        if field not in _FIELD_LABELS or field in errors:
            continue
        val = values.get(field)
        if val is None or val == "":
            continue
        lo = float(bounds["min"])
        hi = float(bounds["max"])
        if float(val) < lo or float(val) > hi:
            errors[field] = f"Enter a value between {lo:.2f} and {hi:.2f}."

    n_items = values.get("n_items")
    n_sellers = values.get("n_sellers")
    if (
        n_items is not None
        and n_sellers is not None
        and "n_sellers" not in errors
        and int(n_sellers) > int(n_items)
    ):
        errors["n_sellers"] = "Seller count cannot be greater than item count."

    return errors


def build_stage1_payload(values: dict[str, Any]) -> dict[str, Any]:
    """Build a Stage 1 request dict with exact API schema keys only."""
    payload: dict[str, Any] = {}
    for field in STAGE1_SCHEMA_FIELDS:
        val = values.get(field)
        if val is None or val == "":
            continue
        if field in ("category", "payment_type") and val == NOT_SPECIFIED_OPTION:
            continue
        if field in ("seller_city", "customer_city") and val == STATE_AVERAGE_OPTION:
            continue
        if field in INT_FIELDS:
            payload[field] = int(val)
        elif field in (
            "est_days",
            "total_price",
            "total_freight",
            "total_weight_g",
            "total_volume_cm3",
            "mean_photos",
            "ship_limit_days",
        ):
            payload[field] = float(val)
        else:
            payload[field] = val
    return payload


def validate_stage2_values(
    carrier_days: Any,
    approve_hours: Any,
    ranges: dict[str, dict[str, float]],
) -> dict[str, str]:
    """Return ``{field: message}`` for missing or out-of-range Stage 2 inputs."""
    errors: dict[str, str] = {}
    for field, val in (
        ("carrier_days", carrier_days),
        ("approve_hours", approve_hours),
    ):
        if val is None or val == "":
            errors[field] = f"{_FIELD_LABELS[field]} is required."
            continue
        bounds = ranges.get(field)
        if bounds:
            lo = float(bounds["min"])
            hi = float(bounds["max"])
            if float(val) < lo or float(val) > hi:
                errors[field] = f"Enter a value between {lo:.2f} and {hi:.2f}."
    return errors


def _api_error_html(error: dict[str, Any]) -> str:
    if error.get("type") == "unreachable":
        return card(
            "<h3>API unreachable</h3>"
            '<p class="dr-empty">Start the FastAPI scoring service before scoring orders:</p>'
            '<div class="dr-code">python -m uvicorn app.api:app --port 8000</div>'
            '<p class="dr-api-note">If the API runs at another address, set the '
            "API_URL environment variable before launching the dashboard.</p>"
        )
    status = error.get("status", "error")
    problems = error.get("problems") or ["The API returned an unexpected error."]
    items = "".join(f"<li>{html.escape(str(p))}</li>" for p in problems)
    return card(
        f"<h3>Could not score order (HTTP {html.escape(str(status))})</h3>"
        f"<ul>{items}</ul>"
    )


def _render_results_panel(meta: dict[str, Any]) -> None:
    ranges = meta.get("ranges", {})
    cutoffs = meta.get("cutoffs", {})
    stage1_result = st.session_state.get("stage1_result")
    stage1_error = st.session_state.get("stage1_error")
    stage1_payload = st.session_state.get("stage1_payload")

    st.markdown("<h3>Risk assessment</h3>", unsafe_allow_html=True)

    if stage1_error:
        st.markdown(
            f'<div aria-live="polite">{_api_error_html(stage1_error)}</div>',
            unsafe_allow_html=True,
        )
        return

    if not stage1_result or not stage1_payload:
        st.markdown(
            '<div aria-live="polite">'
            + card(
                '<p class="dr-empty">Complete the order details and select '
                "Score order to see the Stage 1 risk assessment.</p>"
            )
            + "</div>",
            unsafe_allow_html=True,
        )
        return

    stage1_cutoffs = cutoffs.get("1", {"medium": 0.0, "high": 0.0})
    stage1_html = result_card(
        "At purchase",
        "Stage 1 — purchase-time features",
        stage1_result,
        stage1_cutoffs,
    )
    st.markdown(
        f'<div aria-live="polite">{stage1_html}</div>',
        unsafe_allow_html=True,
    )

    show_stage2 = st.toggle(
        "Add carrier handoff data",
        value=False,
        key="stage2_toggle",
    )

    if show_stage2:
        h1, h2 = st.columns(2)
        with h1:
            lo, hi = _range_bounds(ranges, "carrier_days")
            carrier_days = st.number_input(
                "Days to carrier handoff",
                min_value=lo,
                max_value=hi,
                value=None,
                step=0.5,
                format="%.1f",
                key="stage2_carrier_days",
            )
            carrier_err_slot = st.empty()
        with h2:
            lo, hi = _range_bounds(ranges, "approve_hours")
            approve_hours = st.number_input(
                "Hours to approval",
                min_value=lo,
                max_value=hi,
                value=None,
                step=0.5,
                format="%.1f",
                key="stage2_approve_hours",
            )
            approve_err_slot = st.empty()

        s2_errors = validate_stage2_values(carrier_days, approve_hours, ranges)
        any_entered = carrier_days is not None or approve_hours is not None
        if any_entered:
            if "carrier_days" in s2_errors:
                with carrier_err_slot:
                    _field_error(s2_errors["carrier_days"])
            if "approve_hours" in s2_errors:
                with approve_err_slot:
                    _field_error(s2_errors["approve_hours"])

        if not s2_errors:
            stage2_payload = dict(stage1_payload)
            stage2_payload["carrier_days"] = float(carrier_days)
            stage2_payload["approve_hours"] = float(approve_hours)

            if st.session_state.get("stage2_payload") != stage2_payload:
                st.session_state["stage2_payload"] = stage2_payload
                try:
                    with st.spinner("Updating Stage 2 risk..."):
                        s2_result = api_client.predict_stage2(stage2_payload)
                    st.session_state["stage2_result"] = s2_result
                    st.session_state["stage2_error"] = None
                except api_client.ApiUnreachable as exc:
                    st.session_state["stage2_result"] = None
                    st.session_state["stage2_error"] = {
                        "type": "unreachable",
                        "problems": [str(exc)],
                    }
                except api_client.ApiError as exc:
                    st.session_state["stage2_result"] = None
                    st.session_state["stage2_error"] = {
                        "type": "api_error",
                        "status": exc.status,
                        "problems": exc.problems,
                    }

            stage2_error = st.session_state.get("stage2_error")
            stage2_result = st.session_state.get("stage2_result")
            if stage2_error:
                st.markdown(
                    f'<div aria-live="polite">{_api_error_html(stage2_error)}</div>',
                    unsafe_allow_html=True,
                )
            elif stage2_result:
                stage2_cutoffs = cutoffs.get("2", {"medium": 0.0, "high": 0.0})
                stage2_html = result_card(
                    "After carrier handoff",
                    "Stage 2 — includes handoff and approval delays",
                    stage2_result,
                    stage2_cutoffs,
                    previous_probability=float(stage1_result["probability"]),
                )
                st.markdown(
                    f'<div aria-live="polite">{stage2_html}</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.session_state["stage2_payload"] = None
            st.session_state["stage2_result"] = None
            st.session_state["stage2_error"] = None
            st.caption(
                "Enter both carrier handoff days and approval hours to compute Stage 2 risk."
            )
    else:
        st.session_state["stage2_payload"] = None
        st.session_state["stage2_result"] = None
        st.session_state["stage2_error"] = None

    note = stage1_result.get("note") or meta.get("note", "")
    if note:
        st.markdown(
            f'<p class="dr-api-note">{html.escape(str(note))}</p>',
            unsafe_allow_html=True,
        )


def _render_unreachable_panel() -> None:
    st.markdown(
        card(
            "<h3>API unreachable</h3>"
            '<p class="dr-empty">Start the FastAPI scoring service before scoring orders:</p>'
            '<div class="dr-code">python -m uvicorn app.api:app --port 8000</div>'
            '<p class="dr-api-note">If the API runs at another address, set the '
            "API_URL environment variable before launching the dashboard.</p>"
        ),
        unsafe_allow_html=True,
    )


def _render_top_bar(theme_name: str) -> None:
    is_light = theme_name == "light"
    icon = ":material/dark_mode:" if is_light else ":material/light_mode:"
    tooltip = "Switch to dark theme" if is_light else "Switch to light theme"
    with st.container(key="top_bar"):
        col_brand, col_toggle = st.columns([10, 1], vertical_alignment="center")
        with col_brand:
            st.markdown(brand_bar(), unsafe_allow_html=True)
        with col_toggle:
            st.button(
                "",
                icon=icon,
                type="tertiary",
                help=tooltip,
                key="theme_toggle",
                on_click=_toggle_theme,
            )


def _format_city(city: str) -> str:
    """Format a raw city key for display while keeping the raw value for payloads."""
    if city == STATE_AVERAGE_OPTION:
        return STATE_AVERAGE_OPTION
    return " ".join(str(city).split()).title()


def _city_options(meta: dict[str, Any], state: Optional[str]) -> list[str]:
    if not state:
        return [STATE_AVERAGE_OPTION]
    state_codes = {s.upper() for s in meta.get("states", [])}
    cities = [
        c
        for c in meta.get("cities_by_state", {}).get(state, [])
        if str(c).strip() and str(c).strip().upper() not in state_codes
    ]
    return [STATE_AVERAGE_OPTION] + cities


def _sync_city_key(city_key: str, options: list[str]) -> None:
    current = st.session_state.get(city_key)
    if current is not None and current not in options:
        st.session_state[city_key] = STATE_AVERAGE_OPTION


def _render_example_buttons() -> None:
    examples = load_examples(DEFAULT_SAMPLE_PATH)
    st.markdown(
        '<div class="dr-group-title dr-group-title-first">Example orders</div>',
        unsafe_allow_html=True,
    )
    if not examples:
        st.caption(
            "Example orders unavailable. Add at least three rows to sample/sample_orders.csv."
        )
        return
    cols = st.columns(len(examples))
    for idx, (col, example) in enumerate(zip(cols, examples)):
        with col:
            st.button(
                example.label,
                type="secondary",
                help=example.description,
                key=f"example_btn_{idx}",
                width="stretch",
                on_click=apply_example,
                args=(example, st.session_state),
            )


def _render_score_form(meta: dict[str, Any]) -> None:
    ranges = meta.get("ranges", {})
    categories = [NOT_SPECIFIED_OPTION] + list(meta.get("categories", []))
    payment_types = [NOT_SPECIFIED_OPTION] + list(meta.get("payment_types", []))
    states = state_options(meta.get("states", []))
    submitted = bool(st.session_state.get("score_submitted", False))

    col_form, col_panel = st.columns([1.25, 1.0], gap="large")
    with col_form:
        _render_example_buttons()
        st.caption(REQUIRED_CAPTION)
        # --- Order ---
        st.markdown(
            '<div class="dr-group-title">Order</div>',
            unsafe_allow_html=True,
        )
        category = st.selectbox(
            "Category",
            options=categories,
            index=0,
            key=_widget_key("category"),
        )
        c1, c2 = st.columns(2)
        with c1:
            lo, hi = _range_bounds(ranges, "total_price")
            total_price = st.number_input(
                "Total price *",
                min_value=lo,
                max_value=hi,
                value=None,
                step=1.0,
                format="%.2f",
                key=_widget_key("total_price"),
            )
            price_err_slot = st.empty()
        with c2:
            lo, hi = _range_bounds(ranges, "total_freight")
            total_freight = st.number_input(
                "Total freight *",
                min_value=lo,
                max_value=hi,
                value=None,
                step=1.0,
                format="%.2f",
                key=_widget_key("total_freight"),
            )
            freight_err_slot = st.empty()

        c3, c4 = st.columns(2)
        with c3:
            lo, hi = _range_bounds(ranges, "total_weight_g")
            total_weight_g = st.number_input(
                "Total weight (g)",
                min_value=lo,
                max_value=hi,
                value=None,
                step=50.0,
                format="%.0f",
                key=_widget_key("total_weight_g"),
            )
            weight_err_slot = st.empty()
        with c4:
            lo, hi = _range_bounds(ranges, "total_volume_cm3")
            total_volume_cm3 = st.number_input(
                "Total volume (cm3)",
                min_value=lo,
                max_value=hi,
                value=None,
                step=100.0,
                format="%.0f",
                key=_widget_key("total_volume_cm3"),
            )
            volume_err_slot = st.empty()

        c5, c6 = st.columns(2)
        with c5:
            lo, hi = _range_bounds(ranges, "n_items", is_int=True, fallback_min=1)
            n_items = st.number_input(
                "Item count *",
                min_value=lo,
                max_value=hi,
                value=None,
                step=1,
                key=_widget_key("n_items"),
            )
            items_err_slot = st.empty()
        with c6:
            lo, hi = _range_bounds(ranges, "n_sellers", is_int=True, fallback_min=1)
            n_sellers = st.number_input(
                "Seller count *",
                min_value=lo,
                max_value=hi,
                value=None,
                step=1,
                key=_widget_key("n_sellers"),
            )
            sellers_err_slot = st.empty()

        # --- Route ---
        st.markdown('<div class="dr-group-title">Route</div>', unsafe_allow_html=True)
        r1, r2 = st.columns(2)
        with r1:
            seller_state = st.selectbox(
                "Seller state *",
                options=states,
                index=None,
                placeholder=SELECT_PLACEHOLDER,
                format_func=state_label,
                key=_widget_key("seller_state"),
            )
            seller_state_err_slot = st.empty()
        with r2:
            s_city_opts = _city_options(meta, seller_state)
            _sync_city_key(_widget_key("seller_city"), s_city_opts)
            seller_city = st.selectbox(
                "City (optional)",
                options=s_city_opts,
                index=0,
                format_func=_format_city,
                key=_widget_key("seller_city"),
            )
            if seller_city == STATE_AVERAGE_OPTION:
                st.caption("Uses the seller state average coordinates.")

        r3, r4 = st.columns(2)
        with r3:
            customer_state = st.selectbox(
                "Customer state *",
                options=states,
                index=None,
                placeholder=SELECT_PLACEHOLDER,
                format_func=state_label,
                key=_widget_key("customer_state"),
            )
            customer_state_err_slot = st.empty()
        with r4:
            c_city_opts = _city_options(meta, customer_state)
            _sync_city_key(_widget_key("customer_city"), c_city_opts)
            customer_city = st.selectbox(
                "City (optional)",
                options=c_city_opts,
                index=0,
                format_func=_format_city,
                key=_widget_key("customer_city"),
            )
            if customer_city == STATE_AVERAGE_OPTION:
                st.caption("Uses the customer state average coordinates.")

        # --- Timing ---
        st.markdown('<div class="dr-group-title">Timing</div>', unsafe_allow_html=True)
        t1, t2 = st.columns(2)
        with t1:
            lo, hi = _range_bounds(ranges, "est_days")
            est_days = st.number_input(
                "Estimated delivery days *",
                min_value=lo,
                max_value=hi,
                value=None,
                step=1.0,
                format="%.1f",
                key=_widget_key("est_days"),
            )
            est_days_err_slot = st.empty()
        with t2:
            lo, hi = _range_bounds(ranges, "ship_limit_days")
            ship_limit_days = st.number_input(
                "Seller shipping limit days",
                min_value=lo,
                max_value=hi,
                value=None,
                step=1.0,
                format="%.1f",
                key=_widget_key("ship_limit_days"),
            )
            ship_limit_err_slot = st.empty()

        t3, t4, t5 = st.columns(3)
        with t3:
            month_name = st.selectbox(
                "Purchase month *",
                options=MONTH_NAMES,
                index=None,
                placeholder=SELECT_PLACEHOLDER,
                key=_widget_key("purchase_month"),
            )
            month_err_slot = st.empty()
        with t4:
            weekday_name = st.selectbox(
                "Purchase weekday *",
                options=WEEKDAY_NAMES,
                index=None,
                placeholder=SELECT_PLACEHOLDER,
                key=_widget_key("purchase_weekday"),
            )
            weekday_err_slot = st.empty()
        with t5:
            purchase_hour = st.selectbox(
                "Purchase hour *",
                options=list(range(24)),
                index=None,
                placeholder=SELECT_PLACEHOLDER,
                format_func=lambda h: f"{h:02d}:00",
                key=_widget_key("purchase_hour"),
            )
            hour_err_slot = st.empty()

        # --- Payment ---
        st.markdown('<div class="dr-group-title">Payment</div>', unsafe_allow_html=True)
        p1, p2 = st.columns(2)
        with p1:
            payment_type = st.selectbox(
                "Payment type",
                options=payment_types,
                index=0,
                key=_widget_key("payment_type"),
            )
        with p2:
            lo, hi = _range_bounds(ranges, "installments", is_int=True, fallback_min=0)
            installments = st.number_input(
                "Installments",
                min_value=lo,
                max_value=hi,
                value=None,
                step=1,
                key=_widget_key("installments"),
            )
            installments_err_slot = st.empty()

        values = {
            "category": category,
            "total_price": total_price,
            "total_freight": total_freight,
            "total_weight_g": total_weight_g,
            "total_volume_cm3": total_volume_cm3,
            "n_items": n_items,
            "n_sellers": n_sellers,
            "seller_state": seller_state,
            "seller_city": seller_city,
            "customer_state": customer_state,
            "customer_city": customer_city,
            "est_days": est_days,
            "ship_limit_days": ship_limit_days,
            "purchase_month": (
                MONTH_NAMES.index(month_name) + 1 if month_name in MONTH_NAMES else None
            ),
            "purchase_weekday": (
                WEEKDAY_NAMES.index(weekday_name)
                if weekday_name in WEEKDAY_NAMES
                else None
            ),
            "purchase_hour": purchase_hour,
            "payment_type": payment_type,
            "installments": installments,
        }

        b1, b2, b_status = st.columns([1.2, 1.0, 2.4], vertical_alignment="center")
        with b1:
            score_clicked = st.button("Score order", type="primary", key="score_submit")
        with b2:
            st.button(
                "Reset",
                type="secondary",
                key="score_reset",
                on_click=_reset_form,
            )
        status_slot = b_status.empty()

        if score_clicked:
            st.session_state["score_submitted"] = True
            submitted = True

        errors = validate_stage1_values(values, ranges) if submitted else {}

        error_slots = {
            "total_price": price_err_slot,
            "total_freight": freight_err_slot,
            "total_weight_g": weight_err_slot,
            "total_volume_cm3": volume_err_slot,
            "n_items": items_err_slot,
            "n_sellers": sellers_err_slot,
            "seller_state": seller_state_err_slot,
            "customer_state": customer_state_err_slot,
            "est_days": est_days_err_slot,
            "ship_limit_days": ship_limit_err_slot,
            "purchase_month": month_err_slot,
            "purchase_weekday": weekday_err_slot,
            "purchase_hour": hour_err_slot,
            "installments": installments_err_slot,
        }
        for field_name, slot in error_slots.items():
            if field_name in errors:
                with slot:
                    _field_error(errors[field_name])

        if submitted and errors:
            st.session_state["stage1_result"] = None
            st.session_state["stage1_error"] = None
            with status_slot:
                _field_error(_validation_summary(errors))
        elif score_clicked and not errors:
            payload = build_stage1_payload(values)
            st.session_state["stage1_payload"] = payload
            try:
                with st.spinner("Scoring order..."):
                    result = api_client.predict_stage1(payload)
                st.session_state["stage1_result"] = result
                st.session_state["stage1_error"] = None
                with status_slot:
                    st.caption("Scored — see Risk assessment.")
            except api_client.ApiUnreachable as exc:
                st.session_state["stage1_result"] = None
                st.session_state["stage1_error"] = {
                    "type": "unreachable",
                    "problems": [str(exc)],
                }
                with status_slot:
                    _field_error("API unreachable — see Risk assessment.")
            except api_client.ApiError as exc:
                st.session_state["stage1_result"] = None
                st.session_state["stage1_error"] = {
                    "type": "api_error",
                    "status": exc.status,
                    "problems": exc.problems,
                }
                with status_slot:
                    _field_error("Scoring failed — see Risk assessment.")
        elif st.session_state.get("stage1_result"):
            with status_slot:
                st.caption("Scored — see Risk assessment.")
        elif st.session_state.get("stage1_error"):
            with status_slot:
                _field_error("Scoring failed — see Risk assessment.")

    with col_panel:
        _render_results_panel(meta)


def _render_score_tab() -> None:
    st.markdown("<h2>Score order</h2>", unsafe_allow_html=True)
    notice = st.session_state.pop("loaded_order_notice", None)
    if notice:
        st.info(f"Loaded sample order into the Score form: {notice}")
    try:
        with st.spinner("Loading options from API..."):
            meta = _load_meta_cached()
    except api_client.ApiUnreachable:
        _render_unreachable_panel()
        return
    except api_client.ApiError as exc:
        items = "".join(f"<li>{html.escape(p)}</li>" for p in exc.problems)
        st.markdown(
            card(
                f"<h3>Could not load options (HTTP {exc.status})</h3>"
                f"<ul>{items}</ul>"
            ),
            unsafe_allow_html=True,
        )
        return
    _render_score_form(meta)


def _render_queue_tab() -> None:
    render_queue_tab(DEFAULT_SAMPLE_PATH)


def _render_model_tab(palette: dict[str, Any]) -> None:
    render_model_tab(palette)


def main() -> None:
    st.set_page_config(
        page_title=PAGE_TITLE,
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    theme_name = _ensure_theme()
    palette = get_palette(theme_name)
    st.markdown(build_css(palette), unsafe_allow_html=True)

    _render_top_bar(theme_name)

    tab_score, tab_queue, tab_model = st.tabs(
        ["Score", "Queue", "Model"],
        key="active_tab",
        on_change="rerun",
    )
    active_tab = st.session_state.get("active_tab", "Score")
    with tab_score:
        _render_score_tab()
    with tab_queue:
        if active_tab == "Queue":
            _render_queue_tab()
    with tab_model:
        if active_tab == "Model":
            _render_model_tab(palette)

    st.markdown(
        f'<div class="dr-footer">{FOOTER_TEXT}</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
