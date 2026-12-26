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
    assert LIGHT["bg"] in css_light
    assert DARK["bg"] in css_dark
