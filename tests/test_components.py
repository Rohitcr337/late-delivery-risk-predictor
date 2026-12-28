"""Tests for app.ui.components pure HTML builders."""

from app.ui.components import (
    brand_bar,
    card,
    logo_svg,
    prob_bar,
    reason_list,
    result_card,
    risk_chip,
    stat_card,
)


def test_logo_and_brand_bar():
    svg = logo_svg()
    assert "<svg" in svg
    assert "</svg>" in svg
    bar = brand_bar()
    assert "ETA Guard" in bar
    assert "Two-stage delivery delay risk scoring" in bar
    assert "<svg" in bar


def test_risk_chip_has_text_and_icon_for_all_labels():
    for label, cls in (
        ("Low", "dr-chip-low"),
        ("Medium", "dr-chip-medium"),
        ("High", "dr-chip-high"),
    ):
        html_out = risk_chip(label)
        assert label in html_out
        assert cls in html_out
        assert "<svg" in html_out


def test_prob_bar_markers_and_clamping():
    bar_mid = prob_bar(0.15, medium_cutoff=0.09, high_cutoff=0.18)
    assert "left: 15.00%" in bar_mid
    assert "left: 30.00%" in bar_mid
    assert "width: 25.00%" in bar_mid
    assert "60%+" in bar_mid

    bar_zero = prob_bar(0.0, medium_cutoff=0.09, high_cutoff=0.18)
    assert "width: 0.00%" in bar_zero

    bar_cap = prob_bar(0.6, medium_cutoff=0.09, high_cutoff=0.18)
    assert "width: 100.00%" in bar_cap

    bar_over = prob_bar(0.85, medium_cutoff=0.09, high_cutoff=0.18)
    assert "width: 100.00%" in bar_over
    assert "85.0%" in bar_over
    assert "above 60%+ scale" in bar_over


def test_reason_list_arrows_and_suffix_stripping():
    html_out = reason_list(
        [
            "short estimated delivery window (raises risk)",
            "same state route (lowers risk)",
            "neutral signal",
        ]
    )
    assert "short estimated delivery window" in html_out
    assert "(raises risk)" not in html_out
    assert "dr-reason-up" in html_out
    assert "same state route" in html_out
    assert "(lowers risk)" not in html_out
    assert "dr-reason-down" in html_out
    assert "neutral signal" in html_out
    assert "dr-reason-neutral" in html_out


def test_dynamic_values_are_escaped():
    evil = "<script>alert(1)</script>"
    for out in (
        brand_bar(evil),
        risk_chip(evil),
        reason_list([f"{evil} (raises risk)"]),
        stat_card(evil, evil, evil),
        card("<p>safe</p>", extra_class=evil),
    ):
        assert "<script>" not in out
        assert "&lt;script&gt;" in out


def test_stat_card_renders_fields():
    out = stat_card("Orders scored", "14", "Sample batch")
    assert "Orders scored" in out
    assert "14" in out
    assert "Sample batch" in out


def test_result_card_all_risk_labels_and_formatting():
    cutoffs = {"medium": 0.09, "high": 0.18}
    for label, prob, expected_pct, cls in (
        ("Low", 0.042, "4.2%", "dr-chip-low"),
        ("Medium", 0.136, "13.6%", "dr-chip-medium"),
        ("High", 0.254, "25.4%", "dr-chip-high"),
    ):
        resp = {
            "probability": prob,
            "risk": label,
            "reasons": [
                "short window (raises risk)",
                "local route (lowers risk)",
                "baseline context",
            ],
        }
        out = result_card("At purchase", "Stage 1", resp, cutoffs)
        assert label in out
        assert cls in out
        assert "<svg" in out
        assert expected_pct in out
        assert "short window" in out
        assert "(raises risk)" not in out
        assert "dr-reason-up" in out
        assert "local route" in out
        assert "(lowers risk)" not in out
        assert "dr-reason-down" in out
        assert "baseline context" in out
        assert "dr-reason-neutral" in out
        assert "pp vs Stage 1" not in out


def test_result_card_delta_signs_and_escaping():
    cutoffs = {"medium": 0.075, "high": 0.15}
    evil = "<script>alert(1)</script>"
    up = result_card(
        evil,
        evil,
        {"probability": 0.184, "risk": "High", "reasons": [f"{evil} (raises risk)"]},
        cutoffs,
        previous_probability=0.142,
    )
    assert "+4.2 pp vs Stage 1" in up
    assert "dr-delta-up" in up
    assert "<script>" not in up
    assert "&lt;script&gt;" in up

    down = result_card(
        "After carrier handoff",
        "Stage 2",
        {"probability": 0.132, "risk": "Medium", "reasons": []},
        cutoffs,
        previous_probability=0.142,
    )
    assert "-1.0 pp vs Stage 1" in down
    assert "dr-delta-down" in down

    flat = result_card(
        "After carrier handoff",
        "Stage 2",
        {"probability": 0.142, "risk": "Medium", "reasons": []},
        cutoffs,
        previous_probability=0.142,
    )
    assert "0.0 pp vs Stage 1" in flat
