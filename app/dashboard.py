"""Streamlit operations dashboard for the Two-Stage Delivery Delay Risk Scorer."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from app.ui.components import brand_bar, card
from app.ui.theme import build_css, get_palette, initial_theme, next_theme

APP_TITLE = "Two-Stage Delivery Delay Risk Scoring System"
FOOTER_TEXT = (
    "Model trained offline on the Olist public dataset. "
    "Predicted risk, not live tracking."
)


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


def _render_score_tab() -> None:
    st.markdown("<h2>Score order</h2>", unsafe_allow_html=True)
    st.markdown(
        card(
            '<p class="dr-empty">Enter order details to estimate late delivery risk '
            "at purchase and after carrier handoff.</p>"
        ),
        unsafe_allow_html=True,
    )


def _render_queue_tab() -> None:
    st.markdown("<h2>Queue</h2>", unsafe_allow_html=True)
    st.markdown(
        card(
            '<p class="dr-empty">Sample orders scored at both stages will appear '
            "here.</p>"
        ),
        unsafe_allow_html=True,
    )


def _render_model_tab() -> None:
    st.markdown("<h2>Model</h2>", unsafe_allow_html=True)
    st.markdown(
        card(
            '<p class="dr-empty">Validation and test results, calibration, drift, '
            "and limitations will appear here.</p>"
        ),
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    theme_name = _ensure_theme()
    palette = get_palette(theme_name)
    st.markdown(build_css(palette), unsafe_allow_html=True)

    _render_top_bar(theme_name)

    tab_score, tab_queue, tab_model = st.tabs(["Score", "Queue", "Model"])
    with tab_score:
        _render_score_tab()
    with tab_queue:
        _render_queue_tab()
    with tab_model:
        _render_model_tab()

    st.markdown(
        f'<div class="dr-footer">{FOOTER_TEXT}</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
