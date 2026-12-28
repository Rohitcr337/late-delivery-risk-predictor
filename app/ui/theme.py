"""Design tokens, theme helpers, and Streamlit CSS layer."""

from typing import Any

FONT_STACK = 'Inter, ui-sans-serif, system-ui, "Segoe UI", sans-serif'

LIGHT: dict[str, str] = {
    "name": "light",
    "bg": "#F8FAFC",
    "surface": "#FFFFFF",
    "surface_alt": "#F1F5F9",
    "border": "#7C8BA1",
    "border_subtle": "#CBD5E1",
    "text": "#0F172A",
    "text_muted": "#475569",
    "accent": "#4338CA",
    "accent_text": "#FFFFFF",
    "low_fg": "#0D6962",
    "low_bg": "#E6F7F4",
    "med_fg": "#92400E",
    "med_bg": "#FEF3C7",
    "high_fg": "#9F1239",
    "high_bg": "#FFE4E6",
    "shadow": "0 1px 2px rgba(15, 23, 42, 0.04), 0 4px 12px rgba(15, 23, 42, 0.05)",
    "focus_glow": "0 0 0 3px rgba(67, 56, 202, 0.22)",
    "bar_track": "#E2E8F0",
    "bar_start": "#4F46E5",
    "bar_end": "#3730A3",
    "chart_grid": "#E2E8F0",
    "chart_axis": "#475569",
    "chart_series_1": "#4338CA",
    "chart_series_2": "#0D6962",
    "chart_series_3": "#64748B",
}

DARK: dict[str, str] = {
    "name": "dark",
    "bg": "#0B0F17",
    "surface": "#121826",
    "surface_alt": "#1A2234",
    "border": "#5A6B84",
    "border_subtle": "#263147",
    "text": "#F1F5F9",
    "text_muted": "#94A3B8",
    "accent": "#818CF8",
    "accent_text": "#0B0F17",
    "low_fg": "#5EEAD4",
    "low_bg": "#0F2E2B",
    "med_fg": "#FCD34D",
    "med_bg": "#2E220D",
    "high_fg": "#FDA4AF",
    "high_bg": "#32161E",
    "shadow": "none",
    "focus_glow": "0 0 0 3px rgba(129, 140, 248, 0.35)",
    "bar_track": "#1E293B",
    "bar_start": "#6366F1",
    "bar_end": "#818CF8",
    "chart_grid": "#1E293B",
    "chart_axis": "#94A3B8",
    "chart_series_1": "#818CF8",
    "chart_series_2": "#2DD4BF",
    "chart_series_3": "#94A3B8",
}

_PALETTES = {"light": LIGHT, "dark": DARK}


def get_palette(name: str) -> dict[str, str]:
    """Return the palette dictionary for ``'light'`` or ``'dark'``."""
    return _PALETTES.get(str(name).lower(), LIGHT)


def next_theme(name: str) -> str:
    """Toggle between ``'light'`` and ``'dark'``."""
    return "dark" if str(name).lower() == "light" else "light"


def initial_theme(context_theme: Any) -> str:
    """Resolve initial theme from ``st.context.theme`` or fall back to light."""
    candidate = None
    if isinstance(context_theme, str):
        candidate = context_theme
    elif isinstance(context_theme, dict):
        candidate = context_theme.get("type")
    elif context_theme is not None:
        candidate = getattr(context_theme, "type", None)
    if isinstance(candidate, str) and candidate.lower() in _PALETTES:
        return candidate.lower()
    return "light"


def build_css(palette: dict[str, str]) -> str:
    """Return one stylesheet restyling custom HTML and Streamlit widgets."""
    p = palette
    return f"""
<style>
:root {{
  --dr-bg: {p["bg"]};
  --dr-surface: {p["surface"]};
  --dr-surface-alt: {p["surface_alt"]};
  --dr-border: {p["border"]};
  --dr-border-subtle: {p["border_subtle"]};
  --dr-text: {p["text"]};
  --dr-text-muted: {p["text_muted"]};
  --dr-accent: {p["accent"]};
  --dr-accent-text: {p["accent_text"]};
  --dr-low-fg: {p["low_fg"]};
  --dr-low-bg: {p["low_bg"]};
  --dr-med-fg: {p["med_fg"]};
  --dr-med-bg: {p["med_bg"]};
  --dr-high-fg: {p["high_fg"]};
  --dr-high-bg: {p["high_bg"]};
  --dr-shadow: {p["shadow"]};
  --dr-focus-glow: {p["focus_glow"]};
  --dr-bar-track: {p["bar_track"]};
  --dr-bar-start: {p["bar_start"]};
  --dr-bar-end: {p["bar_end"]};
  --dr-chart-grid: {p["chart_grid"]};
  --dr-chart-axis: {p["chart_axis"]};
  --dr-font: {FONT_STACK};
  color-scheme: {p["name"]};
}}

/* Hide default Streamlit chrome */
header[data-testid="stHeader"],
#MainMenu,
footer,
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
[data-testid="stSidebar"],
[data-testid="collapsedControl"] {{
  display: none !important;
  visibility: hidden !important;
  height: 0 !important;
}}

/* Base canvas and typography */
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
  background-color: var(--dr-bg) !important;
  color: var(--dr-text) !important;
  font-family: var(--dr-font) !important;
  font-size: 14px;
  color-scheme: {p["name"]};
}}

[data-testid="stMainBlockContainer"], .block-container {{
  max-width: 1200px !important;
  margin-left: auto !important;
  margin-right: auto !important;
  padding-top: 0 !important;
  padding-bottom: 32px !important;
  padding-left: 24px !important;
  padding-right: 24px !important;
}}

h1 {{
  font-size: 28px !important;
  line-height: 1.25 !important;
  font-weight: 650 !important;
  color: var(--dr-text) !important;
  letter-spacing: -0.02em;
  margin: 0 0 8px 0 !important;
}}
h2 {{
  font-size: 20px !important;
  line-height: 1.3 !important;
  font-weight: 600 !important;
  color: var(--dr-text) !important;
  letter-spacing: -0.015em;
  margin: 0 0 8px 0 !important;
}}
h3 {{
  font-size: 16px !important;
  line-height: 1.35 !important;
  font-weight: 600 !important;
  color: var(--dr-text) !important;
  margin: 0 0 6px 0 !important;
}}
p, li, span, label, div {{
  font-family: var(--dr-font);
}}
[data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] span {{
  color: var(--dr-text) !important;
  font-size: 14px;
  line-height: 1.5;
}}
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p,
[data-testid="stCaptionContainer"] span,
.stCaption {{
  color: var(--dr-text-muted) !important;
  background-color: transparent !important;
  font-size: 12px !important;
}}

/* Sticky top bar */
.st-key-top_bar {{
  position: sticky;
  top: 0;
  z-index: 50;
  background-color: var(--dr-bg) !important;
  border-bottom: 1px solid var(--dr-border-subtle);
  padding: 12px 0 12px 0;
  margin-bottom: 16px;
}}
.st-key-top_bar [data-testid="stHorizontalBlock"] {{
  align-items: center !important;
}}
.st-key-top_bar .stButton {{
  display: flex;
  justify-content: flex-end;
  width: 100%;
}}
.st-key-top_bar .st-key-theme_toggle {{
  width: 100%;
}}
.st-key-top_bar button[kind="tertiary"] {{
  color: var(--dr-text) !important;
  background-color: var(--dr-surface) !important;
  border: 1px solid var(--dr-border) !important;
  border-radius: 10px !important;
  width: 40px !important;
  min-width: 40px !important;
  height: 40px !important;
  padding: 0 !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  box-shadow: var(--dr-shadow);
}}
.st-key-top_bar button[kind="tertiary"] span,
.st-key-top_bar button[kind="tertiary"] svg {{
  color: var(--dr-text) !important;
  fill: var(--dr-text) !important;
}}
.st-key-top_bar button[kind="tertiary"]:hover {{
  background-color: var(--dr-surface-alt) !important;
  border-color: var(--dr-accent) !important;
}}

/* Brand bar */
.dr-brand {{
  display: inline-flex;
  align-items: center;
  gap: 10px;
  color: var(--dr-text);
  text-decoration: none;
}}
.dr-brand-logo {{
  width: 32px;
  height: 32px;
  flex-shrink: 0;
  display: block;
}}
.dr-brand-text {{
  font-size: 16px;
  font-weight: 650;
  letter-spacing: -0.015em;
  color: var(--dr-text);
  line-height: 1.1;
}}
.dr-brand-texts {{
  display: inline-flex;
  flex-direction: column;
  line-height: 1.15;
}}
.dr-brand-tag {{
  font-size: 11px;
  font-weight: 500;
  color: var(--dr-text-muted);
  letter-spacing: 0;
  white-space: nowrap;
}}

/* Cards and containers */
.dr-card {{
  background-color: var(--dr-surface);
  color: var(--dr-text);
  border: 1px solid var(--dr-border);
  border-radius: 12px;
  padding: 20px;
  box-shadow: var(--dr-shadow);
  margin-bottom: 16px;
}}
.dr-card-muted {{
  background-color: var(--dr-surface-alt);
  color: var(--dr-text);
  border: 1px solid var(--dr-border);
  border-radius: 12px;
  padding: 16px 20px;
  margin-bottom: 16px;
}}
.dr-group-title {{
  font-size: 12px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--dr-text-muted);
  margin: 16px 0 8px 0;
  padding-bottom: 6px;
  border-bottom: 1px solid var(--dr-border-subtle);
}}
.dr-group-title-first {{
  margin-top: 0;
}}
.dr-empty {{
  color: var(--dr-text-muted);
  font-size: 14px;
  line-height: 1.5;
  margin: 0;
}}
.dr-api-note {{
  color: var(--dr-text-muted);
  font-size: 12px;
  line-height: 1.45;
  margin-top: 8px;
}}
.dr-field-error {{
  color: var(--dr-high-fg);
  font-size: 12px;
  line-height: 1.35;
  margin: 2px 0 8px 0;
}}
.dr-footer {{
  border-top: 1px solid var(--dr-border-subtle);
  margin-top: 32px;
  padding-top: 16px;
  color: var(--dr-text-muted);
  font-size: 12px;
  text-align: left;
}}
.dr-code {{
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 12px;
  background-color: var(--dr-surface-alt);
  color: var(--dr-text);
  border: 1px solid var(--dr-border-subtle);
  border-radius: 8px;
  padding: 10px 12px;
  margin: 8px 0;
  overflow-x: auto;
  white-space: pre;
}}

/* Risk chips */
.dr-chip {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 600;
  line-height: 1.2;
  letter-spacing: 0.01em;
  white-space: nowrap;
}}
.dr-chip svg {{
  width: 14px;
  height: 14px;
  flex-shrink: 0;
}}
.dr-chip-low {{
  color: var(--dr-low-fg);
  background-color: var(--dr-low-bg);
}}
.dr-chip-medium {{
  color: var(--dr-med-fg);
  background-color: var(--dr-med-bg);
}}
.dr-chip-high {{
  color: var(--dr-high-fg);
  background-color: var(--dr-high-bg);
}}
.dr-chip-neutral {{
  color: var(--dr-text);
  background-color: var(--dr-surface-alt);
}}

/* Result card and probability bar */
.dr-result-header {{
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 12px;
  margin-bottom: 12px;
}}
.dr-stage-title {{
  font-size: 16px;
  font-weight: 600;
  color: var(--dr-text);
  margin: 0;
}}
.dr-stage-sub {{
  font-size: 12px;
  color: var(--dr-text-muted);
  margin: 2px 0 0 0;
}}
.dr-prob-row {{
  display: flex;
  align-items: baseline;
  gap: 12px;
  flex-wrap: wrap;
  margin-bottom: 12px;
}}
.dr-prob-value {{
  font-size: 32px;
  font-weight: 650;
  line-height: 1.1;
  color: var(--dr-text);
  font-variant-numeric: tabular-nums;
  letter-spacing: -0.02em;
}}
.dr-delta {{
  font-size: 13px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  color: var(--dr-text-muted);
}}
.dr-delta-up {{
  color: var(--dr-high-fg);
}}
.dr-delta-down {{
  color: var(--dr-low-fg);
}}
.dr-prob-bar-wrap {{
  margin: 8px 0 16px 0;
}}
.dr-prob-track {{
  position: relative;
  height: 10px;
  border-radius: 999px;
  background-color: var(--dr-bar-track);
  overflow: visible;
}}
.dr-prob-fill {{
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, var(--dr-bar-start), var(--dr-bar-end));
}}
.dr-prob-marker {{
  position: absolute;
  top: -3px;
  width: 2px;
  height: 16px;
  background-color: var(--dr-text);
  transform: translateX(-50%);
  border-radius: 1px;
  opacity: 0.7;
}}
.dr-prob-scale {{
  display: flex;
  justify-content: space-between;
  font-size: 11px;
  color: var(--dr-text-muted);
  font-variant-numeric: tabular-nums;
  margin-top: 6px;
}}

/* Reasons */
.dr-reasons-title {{
  font-size: 12px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--dr-text-muted);
  margin: 0 0 8px 0;
}}
.dr-reason-list {{
  list-style: none;
  padding: 0;
  margin: 0;
  display: flex;
  flex-direction: column;
  gap: 8px;
}}
.dr-reason-item {{
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 14px;
  line-height: 1.4;
  color: var(--dr-text);
  padding: 8px 10px;
  border-radius: 8px;
  background-color: var(--dr-surface-alt);
}}
.dr-reason-icon {{
  width: 16px;
  height: 16px;
  flex-shrink: 0;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}}
.dr-reason-up {{
  color: var(--dr-high-fg);
}}
.dr-reason-down {{
  color: var(--dr-low-fg);
}}
.dr-reason-neutral {{
  color: var(--dr-text-muted);
}}
.dr-reason-dir {{
  margin-left: auto;
  font-size: 11px;
  color: var(--dr-text-muted);
  white-space: nowrap;
}}

/* Stat card */
.dr-stat-card {{
  background-color: var(--dr-surface);
  color: var(--dr-text);
  border: 1px solid var(--dr-border);
  border-radius: 12px;
  padding: 16px;
  box-shadow: var(--dr-shadow);
}}
.dr-stat-label {{
  font-size: 12px;
  font-weight: 500;
  color: var(--dr-text-muted);
  margin: 0 0 4px 0;
}}
.dr-stat-value {{
  font-size: 24px;
  font-weight: 650;
  line-height: 1.2;
  color: var(--dr-text);
  font-variant-numeric: tabular-nums;
  margin: 0;
}}
.dr-stat-caption {{
  font-size: 12px;
  color: var(--dr-text-muted);
  margin: 4px 0 0 0;
}}

/* Responsive tables and chart text */
.dr-table-scroll {{
  width: 100%;
  overflow-x: auto;
}}
.dr-table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 14px;
  font-variant-numeric: tabular-nums;
  background-color: var(--dr-surface);
  color: var(--dr-text);
}}
.dr-table th {{
  text-align: left;
  font-size: 12px;
  font-weight: 600;
  color: var(--dr-text-muted);
  background-color: var(--dr-surface);
  padding: 10px 12px;
  border-bottom: 1px solid var(--dr-border-subtle);
}}
.dr-table td {{
  color: var(--dr-text);
  background-color: var(--dr-surface);
  padding: 10px 12px;
  border-bottom: 1px solid var(--dr-border-subtle);
}}
[data-testid="stVegaLiteChart"] text,
.vega-embed text {{
  fill: var(--dr-chart-axis) !important;
}}

/* Tabs (react-aria) */
[role="tablist"] {{
  gap: 8px;
  background-color: transparent;
  border-bottom: 1px solid var(--dr-border-subtle);
  margin-bottom: 16px;
}}
[role="tab"] {{
  color: var(--dr-text-muted) !important;
  background-color: transparent !important;
  border: none !important;
  font-weight: 500 !important;
  font-size: 14px !important;
  padding: 8px 14px !important;
}}
[role="tab"]:hover {{
  color: var(--dr-text) !important;
  background-color: var(--dr-surface-alt) !important;
}}
[role="tab"][aria-selected="true"] {{
  color: var(--dr-text) !important;
  font-weight: 600 !important;
  box-shadow: inset 0 -2px 0 var(--dr-accent);
}}

/* Input labels */
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] label,
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] span {{
  color: var(--dr-text) !important;
  font-size: 13px !important;
  font-weight: 500 !important;
}}

/* Text and number inputs, placeholders, disabled state, and steppers */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea {{
  background-color: var(--dr-surface) !important;
  color: var(--dr-text) !important;
  -webkit-text-fill-color: var(--dr-text) !important;
  caret-color: var(--dr-text) !important;
  border: 1px solid var(--dr-border) !important;
  border-radius: 8px !important;
  font-size: 14px !important;
  font-variant-numeric: tabular-nums;
}}
[data-testid="stTextInput"] input::placeholder,
[data-testid="stNumberInput"] input::placeholder,
[data-testid="stTextArea"] textarea::placeholder,
[data-testid="stSelectbox"] input::placeholder {{
  color: var(--dr-text-muted) !important;
  -webkit-text-fill-color: var(--dr-text-muted) !important;
  opacity: 1 !important;
}}
[data-testid="stNumberInput"] [data-baseweb="input"],
[data-testid="stTextInput"] [data-baseweb="input"],
[data-testid="stTextInput"] [data-baseweb="base-input"],
[data-testid="stNumberInput"] [data-baseweb="base-input"],
[data-testid="stTextArea"] [data-baseweb="textarea"] {{
  background-color: var(--dr-surface) !important;
  color: var(--dr-text) !important;
  border: 1px solid var(--dr-border) !important;
  border-radius: 8px !important;
}}
/* Number input container and stepper buttons (react-aria) */
[data-testid="stNumberInputContainer"] {{
  background-color: var(--dr-surface) !important;
  border: 1px solid var(--dr-border) !important;
  border-radius: 8px !important;
}}
[data-testid="stNumberInput"] input {{
  background-color: transparent !important;
  border: none !important;
}}
[data-testid="stNumberInput"] [data-testid="stNumberInputStepDown"],
[data-testid="stNumberInput"] [data-testid="stNumberInputStepUp"] {{
  background-color: transparent !important;
  color: var(--dr-text) !important;
  border: none !important;
}}
[data-testid="stNumberInput"] [data-testid="stNumberInputStepDown"] svg,
[data-testid="stNumberInput"] [data-testid="stNumberInputStepUp"] svg {{
  color: var(--dr-text) !important;
  fill: var(--dr-text) !important;
}}
[data-testid="stNumberInput"] [data-testid="stNumberInputStepDown"]:hover,
[data-testid="stNumberInput"] [data-testid="stNumberInputStepUp"]:hover {{
  background-color: var(--dr-surface) !important;
}}
[data-testid="stNumberInputContainer"] > div:has(> [data-testid="stNumberInputStepDown"]) {{
  background-color: var(--dr-surface-alt) !important;
  border-left: 1px solid var(--dr-border-subtle) !important;
}}
input:disabled,
textarea:disabled,
button:disabled,
[aria-disabled="true"] {{
  background-color: var(--dr-surface-alt) !important;
  color: var(--dr-text-muted) !important;
  -webkit-text-fill-color: var(--dr-text-muted) !important;
  border-color: var(--dr-border-subtle) !important;
  opacity: 1 !important;
  cursor: not-allowed !important;
}}

/* Selectbox trigger (react-aria combobox) */
[data-testid="stSelectbox"] [role="group"] {{
  background-color: var(--dr-surface) !important;
  color: var(--dr-text) !important;
  border: 1px solid var(--dr-border) !important;
  border-radius: 8px !important;
  min-width: 0 !important;
}}
[data-testid="stSelectbox"] input[role="combobox"] {{
  color: var(--dr-text) !important;
  -webkit-text-fill-color: var(--dr-text) !important;
  caret-color: var(--dr-text) !important;
  background-color: transparent !important;
  font-size: 14px !important;
}}
[data-testid="stSelectbox"] input[role="combobox"]::placeholder {{
  color: var(--dr-text-muted) !important;
  -webkit-text-fill-color: var(--dr-text-muted) !important;
  opacity: 1 !important;
}}
[data-testid="stSelectbox"] button[aria-label="Open"],
[data-testid="stSelectbox"] button[aria-label="Open"] svg {{
  color: var(--dr-text) !important;
  fill: var(--dr-text) !important;
}}

/* Dropdown listbox and options (portaled outside .stApp) */
[role="listbox"] {{
  background-color: var(--dr-surface) !important;
  color: var(--dr-text) !important;
  border: 1px solid var(--dr-border) !important;
  border-radius: 8px !important;
}}
[role="option"] {{
  background-color: transparent !important;
  color: var(--dr-text) !important;
  font-size: 14px !important;
  white-space: normal !important;
  overflow-wrap: anywhere !important;
}}
[role="option"]:hover,
[role="option"][aria-selected="true"],
[role="option"][data-focused="true"],
[role="option"][data-hovered="true"] {{
  background-color: var(--dr-surface-alt) !important;
  color: var(--dr-text) !important;
}}

/* Buttons */
[data-testid="stButton"] button[kind="primary"] {{
  background-color: var(--dr-accent) !important;
  color: var(--dr-accent-text) !important;
  border: 1px solid transparent !important;
  border-radius: 8px !important;
  font-weight: 600 !important;
  font-size: 14px !important;
  padding: 8px 16px !important;
}}
[data-testid="stButton"] button[kind="primary"] p,
[data-testid="stButton"] button[kind="primary"] span,
[data-testid="stButton"] button[kind="primary"] svg {{
  color: var(--dr-accent-text) !important;
  fill: var(--dr-accent-text) !important;
}}
[data-testid="stButton"] button[kind="primary"]:hover {{
  filter: brightness(1.06);
}}
[data-testid="stButton"] button[kind="secondary"] {{
  background-color: var(--dr-surface) !important;
  color: var(--dr-text) !important;
  border: 1px solid var(--dr-border) !important;
  border-radius: 8px !important;
  font-weight: 500 !important;
  font-size: 14px !important;
  padding: 8px 16px !important;
}}
[data-testid="stButton"] button[kind="secondary"] p,
[data-testid="stButton"] button[kind="secondary"] span,
[data-testid="stButton"] button[kind="secondary"] svg {{
  color: var(--dr-text) !important;
  fill: var(--dr-text) !important;
}}
[data-testid="stButton"] button[kind="secondary"]:hover {{
  background-color: var(--dr-surface-alt) !important;
  border-color: var(--dr-accent) !important;
}}
[data-testid="stButton"] button[kind="tertiary"] {{
  color: var(--dr-text-muted) !important;
  background-color: transparent !important;
  border-radius: 8px !important;
}}
[data-testid="stButton"] button[kind="tertiary"] p,
[data-testid="stButton"] button[kind="tertiary"] span,
[data-testid="stButton"] button[kind="tertiary"] svg {{
  color: var(--dr-text-muted) !important;
  fill: var(--dr-text-muted) !important;
}}
[data-testid="stButton"] button[kind="tertiary"]:hover {{
  color: var(--dr-text) !important;
  background-color: var(--dr-surface-alt) !important;
}}

/* Toggle switch */
[data-testid="stToggle"] label,
[data-testid="stToggle"] label p,
[data-testid="stToggle"] label span {{
  color: var(--dr-text) !important;
}}
[data-testid="stToggle"] [data-baseweb="checkbox"] {{
  border-color: var(--dr-border) !important;
}}

/* Expanders */
[data-testid="stExpander"] details {{
  background-color: var(--dr-surface) !important;
  color: var(--dr-text) !important;
  border: 1px solid var(--dr-border-subtle) !important;
  border-radius: 12px !important;
}}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary span,
[data-testid="stExpander"] summary svg {{
  color: var(--dr-text) !important;
  fill: var(--dr-text) !important;
  font-weight: 500 !important;
}}

/* Tooltips and alerts */
[role="tooltip"],
[data-testid="stTooltipContent"] {{
  background-color: var(--dr-surface-alt) !important;
  color: var(--dr-text) !important;
  border: 1px solid var(--dr-border) !important;
}}
[data-testid="stTooltipContent"] [data-testid="stMarkdownContainer"],
[data-testid="stTooltipContent"] p,
[data-testid="stTooltipContent"] span {{
  color: var(--dr-text) !important;
}}
[data-testid="stAlert"] {{
  background-color: var(--dr-surface) !important;
  color: var(--dr-text) !important;
  border: 1px solid var(--dr-border) !important;
  border-radius: 10px !important;
}}
[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] svg {{
  color: var(--dr-text) !important;
  fill: var(--dr-text) !important;
}}

/* Spinner */
[data-testid="stSpinner"] p,
[data-testid="stSpinner"] span {{
  color: var(--dr-text-muted) !important;
}}

/* Accessible focus ring */
button:focus-visible,
input:focus-visible,
select:focus-visible,
textarea:focus-visible,
[tabindex]:focus-visible {{
  outline: 2px solid var(--dr-accent) !important;
  outline-offset: 2px !important;
  box-shadow: var(--dr-focus-glow) !important;
  border-color: var(--dr-accent) !important;
}}

/* Reduced motion */
@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important;
    scroll-behavior: auto !important;
  }}
}}

/* Responsive adjustments */
@media (max-width: 640px) {{
  [data-testid="stMainBlockContainer"], .block-container {{
    padding-left: 12px !important;
    padding-right: 12px !important;
  }}
  .dr-card {{
    padding: 16px;
  }}
  .dr-prob-value {{
    font-size: 26px;
  }}
  .dr-brand-tag {{
    display: none;
  }}
}}
</style>
""".strip()
