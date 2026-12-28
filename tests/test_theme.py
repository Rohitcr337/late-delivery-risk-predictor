"""Tests for app.ui.theme palettes, contrast, and CSS generation."""

from types import SimpleNamespace

from app.ui.theme import DARK, LIGHT, build_css, get_palette, initial_theme, next_theme


def _relative_luminance(hex_color: str) -> float:
    color = hex_color.lstrip("#")
    r, g, b = (int(color[i : i + 2], 16) / 255.0 for i in (0, 2, 4))

    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def _contrast_ratio(fg: str, bg: str) -> float:
    l1 = _relative_luminance(fg)
    l2 = _relative_luminance(bg)
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def test_palettes_have_identical_keys():
    assert set(LIGHT.keys()) == set(DARK.keys())
    expected = {
        "bg",
        "surface",
        "surface_alt",
        "border",
        "text",
        "text_muted",
        "accent",
        "accent_text",
        "low_fg",
        "low_bg",
        "med_fg",
        "med_bg",
        "high_fg",
        "high_bg",
        "shadow",
        "bar_track",
        "bar_start",
        "bar_end",
        "chart_grid",
        "chart_axis",
        "chart_series_1",
        "chart_series_2",
        "chart_series_3",
    }
    assert expected.issubset(set(LIGHT.keys()))


def test_wcag_aa_contrast_both_themes():
    pairs = [
        ("text", "bg"),
        ("text", "surface"),
        ("text_muted", "surface"),
        ("accent_text", "accent"),
        ("low_fg", "low_bg"),
        ("med_fg", "med_bg"),
        ("high_fg", "high_bg"),
    ]
    for name, palette in (("light", LIGHT), ("dark", DARK)):
        for fg_key, bg_key in pairs:
            ratio = _contrast_ratio(palette[fg_key], palette[bg_key])
            assert ratio >= 4.5, (
                f"{name}: {fg_key} ({palette[fg_key]}) on {bg_key} "
                f"({palette[bg_key]}) has contrast {ratio:.2f} < 4.5"
            )


def test_next_theme_flips():
    assert next_theme("light") == "dark"
    assert next_theme("dark") == "light"
    assert next_theme("LIGHT") == "dark"


def test_get_palette_returns_matching_dict():
    assert get_palette("light") is LIGHT
    assert get_palette("dark") is DARK
    assert get_palette("unknown") is LIGHT


def test_initial_theme_resolution_and_fallback():
    assert initial_theme(None) == "light"
    assert initial_theme("dark") == "dark"
    assert initial_theme("light") == "light"
    assert initial_theme("system") == "light"
    assert initial_theme({"type": "dark"}) == "dark"
    assert initial_theme(SimpleNamespace(type="dark")) == "dark"
    assert initial_theme(SimpleNamespace(type=None)) == "light"
    assert initial_theme(SimpleNamespace()) == "light"


def test_build_css_differs_and_hides_chrome():
    css_light = build_css(LIGHT)
    css_dark = build_css(DARK)
    assert css_light != css_dark
    for css in (css_light, css_dark):
        assert 'header[data-testid="stHeader"]' in css
        assert "#MainMenu" in css
        assert "footer" in css
        assert "focus-visible" in css
        assert "prefers-reduced-motion" in css
        assert "-webkit-text-fill-color" in css
        assert "::placeholder" in css
    assert LIGHT["bg"] in css_light
    assert DARK["bg"] in css_dark
    assert "color-scheme: light;" in css_light
    assert "color-scheme: dark;" in css_dark


# (selector_substring, foreground_token, background_token, min_ratio)
AUDIT_PAIRS = [
    ('[data-testid="stWidgetLabel"]', "text", "bg", 4.5),
    ('[data-testid="stCaptionContainer"]', "text_muted", "bg", 4.5),
    ('[data-testid="stMarkdownContainer"]', "text", "bg", 4.5),
    ('[data-testid="stTextInput"] input', "text", "surface", 4.5),
    ('[data-testid="stNumberInput"] input', "text", "surface", 4.5),
    ("::placeholder", "text_muted", "surface", 4.5),
    ("input:disabled", "text_muted", "surface_alt", 4.5),
    ('[data-testid="stButton"] button[kind="primary"]', "accent_text", "accent", 4.5),
    ('[data-testid="stButton"] button[kind="secondary"]', "text", "surface", 4.5),
    ('[data-testid="stButton"] button[kind="tertiary"]', "text_muted", "bg", 4.5),
    ('.st-key-top_bar button[kind="tertiary"]', "text", "surface", 4.5),
    ('[role="tab"]', "text_muted", "bg", 4.5),
    ('[role="tab"][aria-selected="true"]', "text", "bg", 4.5),
    ('[data-testid="stToggle"] label', "text", "bg", 4.5),
    ('[data-testid="stAlert"]', "text", "surface", 4.5),
    ('[data-testid="stSpinner"]', "text_muted", "bg", 4.5),
    ('[role="tooltip"]', "text", "surface_alt", 4.5),
    ('[data-testid="stTooltipContent"]', "text", "surface_alt", 4.5),
    ('[data-testid="stExpander"] details', "text", "surface", 4.5),
    (".dr-table th", "text_muted", "surface", 4.5),
    (".dr-table td", "text", "surface", 4.5),
    (".dr-field-error", "high_fg", "bg", 4.5),
    ('[data-testid="stVegaLiteChart"] text', "chart_axis", "surface", 4.5),
    # Non-text UI component contrast (WCAG 1.4.11 >= 3.0:1)
    ("border (input/select)", "border", "surface", 3.0),
    ("focus-visible", "accent", "surface", 3.0),
    ("focus-visible (on bg)", "accent", "bg", 3.0),
]


# Selectors that failed the rendered-page audit: the rule must exist in
# build_css output and use the palette token for the expected colour role.
REAL_DOM_RULES = [
    # (selector, css_var_fragment_that_must_appear_in_its_rule)
    ('[data-testid="stSelectbox"] [role="group"]', "var(--dr-surface)"),
    ('[data-testid="stSelectbox"] input[role="combobox"]', "var(--dr-text)"),
    ('[role="listbox"]', "var(--dr-surface)"),
    ('[role="option"]', "var(--dr-text)"),
    ('[role="option"][aria-selected="true"]', "var(--dr-surface-alt)"),
    ('[data-testid="stNumberInputContainer"]', "var(--dr-surface)"),
    ('[data-testid="stNumberInput"] [data-testid="stNumberInputStepDown"]', "var(--dr-text)"),
    ("[role=\"tab\"]", "var(--dr-text-muted)"),
    ('[role="tab"][aria-selected="true"]', "var(--dr-text)"),
    ('[data-testid="stTooltipContent"]', "var(--dr-surface-alt)"),
    (".dr-card", "var(--dr-border)"),
]


def _rule_block(css: str, selector: str) -> str:
    """Return the ``{...}`` body of the first rule whose selector list
    contains ``selector``."""
    idx = css.find(selector)
    assert idx != -1, f"selector {selector!r} not found in CSS"
    open_idx = css.find("{", idx)
    close_idx = css.find("}", open_idx)
    return css[open_idx : close_idx + 1]


def test_css_audit_both_themes_and_palette_only_colors():
    import re

    for name, palette in (("light", LIGHT), ("dark", DARK)):
        css = build_css(palette)
        # Every hex color in CSS must come from the active palette dict.
        palette_hex = {
            v.upper() for v in palette.values() if isinstance(v, str) and v.startswith("#")
        }
        css_hex = {m.upper() for m in re.findall(r"#[0-9a-fA-F]{3,6}\b", css)}
        stray = css_hex - palette_hex
        assert not stray, f"{name}: CSS contains non-palette hex colors: {sorted(stray)}"

        for selector, fg_key, bg_key, min_ratio in AUDIT_PAIRS:
            if not selector.startswith("border") and not selector.startswith("focus-visible ("):
                assert selector in css, f"{name}: missing CSS rule for {selector!r}"
            ratio = _contrast_ratio(palette[fg_key], palette[bg_key])
            assert ratio >= min_ratio, (
                f"{name}: {selector} ({fg_key}={palette[fg_key]} on "
                f"{bg_key}={palette[bg_key]}) ratio={ratio:.2f} < {min_ratio}"
            )


def test_real_dom_selectors_have_palette_rules():
    """Every selector that failed the rendered-page audit must have a rule
    in build_css that uses the expected palette token."""
    for name, palette in (("light", LIGHT), ("dark", DARK)):
        css = build_css(palette)
        for selector, token in REAL_DOM_RULES:
            block = _rule_block(css, selector)
            assert token in block, (
                f"{name}: rule for {selector!r} does not use {token} "
                f"(block: {block[:160]!r})"
            )


def test_card_border_uses_border_token_not_subtle():
    for palette in (LIGHT, DARK):
        css = build_css(palette)
        block = _rule_block(css, ".dr-card {")
        assert "var(--dr-border)" in block
        assert "var(--dr-border-subtle)" not in block
