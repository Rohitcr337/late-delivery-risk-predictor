"""Tests for the Model tab rendering from reports/model_summary.json."""

import html
import json
from pathlib import Path
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest

from app import client as api_client
from app.ui.model_tab import (
    build_monthly_lift_chart,
    load_summary,
    render_band_cutoffs_html,
    render_calibration_html,
    render_limits_html,
    render_model_table_html,
)
from app.ui.theme import get_palette

APP_PATH = str(Path(__file__).resolve().parent.parent / "app" / "dashboard.py")


def _summary():
    return {
        "models": [
            {
                "key": "logreg_stage1",
                "label": "Logistic regression (Stage 1)",
                "stage": 1,
                "valid": {"base_rate": 0.101, "pr_auc": 0.211, "lift": 2.09, "roc_auc": 0.711},
                "test": {"base_rate": 0.042, "pr_auc": 0.312, "lift": 7.43, "roc_auc": 0.812},
            },
            {
                "key": "lgbm_stage1",
                "label": "LightGBM (Stage 1)",
                "stage": 1,
                "valid": {"base_rate": 0.101, "pr_auc": 0.221, "lift": 2.19, "roc_auc": 0.721},
                "test": {"base_rate": 0.042, "pr_auc": 0.322, "lift": 7.67, "roc_auc": 0.822},
            },
            {
                "key": "logreg_stage2",
                "label": "Logistic regression (Stage 2)",
                "stage": 2,
                "valid": {"base_rate": 0.101, "pr_auc": 0.231, "lift": 2.29, "roc_auc": 0.731},
                "test": {"base_rate": 0.042, "pr_auc": 0.332, "lift": 7.90, "roc_auc": 0.832},
            },
            {
                "key": "lgbm_stage2",
                "label": "LightGBM (Stage 2)",
                "stage": 2,
                "valid": {"base_rate": 0.101, "pr_auc": 0.241, "lift": 2.39, "roc_auc": 0.741},
                "test": {"base_rate": 0.042, "pr_auc": 0.342, "lift": 8.14, "roc_auc": 0.842},
            },
        ],
        "monthly_lift": [
            {"month": "2018-05", "stage": "Stage 1", "lift": 3.11, "pr_auc": 0.13, "base_rate": 0.04},
            {"month": "2018-06", "stage": "Stage 1", "lift": 3.66, "pr_auc": 0.14, "base_rate": 0.04},
            {"month": "2018-05", "stage": "Stage 2", "lift": 4.55, "pr_auc": 0.19, "base_rate": 0.04},
            {"month": "2018-06", "stage": "Stage 2", "lift": 5.10, "pr_auc": 0.20, "base_rate": 0.04},
        ],
        "calibration": {
            "1": {
                "stage": 1,
                "method": "sigmoid",
                "brier_before": 0.1390,
                "brier_after": 0.0380,
                "ece_before": 0.2860,
                "ece_after": 0.0420,
                "base_rate": 0.0812,
                "n_rows": 4341,
                "slice_label": "later holdout slice of the validation part",
                "source": "recomputed on validation data",
                "in_sample": {
                    "label": "in-sample on all validation",
                    "brier_before": 0.1890,
                    "brier_after": 0.0834,
                    "ece_before": 0.3030,
                    "ece_after": 0.0068,
                    "base_rate": 0.1054,
                },
            },
            "2": {
                "stage": 2,
                "method": "sigmoid",
                "brier_before": 0.1130,
                "brier_after": 0.0330,
                "ece_before": 0.2430,
                "ece_after": 0.0340,
                "base_rate": 0.0798,
                "n_rows": 4341,
                "slice_label": "later holdout slice of the validation part",
                "source": "recomputed on validation data",
                "in_sample": {
                    "label": "in-sample on all validation",
                    "brier_before": 0.1730,
                    "brier_after": 0.0787,
                    "ece_before": 0.2740,
                    "ece_after": 0.0047,
                    "base_rate": 0.1054,
                },
            },
        },
        "bands": {
            "1": {
                "medium_cutoff": 0.09000000000000001,
                "high_cutoff": 0.18000000000000002,
                "medium_pct": "9.0%",
                "high_pct": "18.0%",
            },
            "2": {
                "medium_cutoff": 0.075,
                "high_cutoff": 0.15,
                "medium_pct": "7.5%",
                "high_pct": "15.0%",
            },
        },
        "costs": {"cost_false_alarm": 1.0, "cost_missed_late": 5.0, "note": "costs are assumptions"},
        "periods": {
            "train": {"rows": 1234, "first_purchase": "2016-09-15", "last_purchase": "2018-03-03", "late_rate": 0.0681},
            "valid": {"rows": 2345, "first_purchase": "2018-03-03", "last_purchase": "2018-05-05", "late_rate": 0.1054},
            "test": {"rows": 3456, "first_purchase": "2018-05-05", "last_purchase": "2018-08-29", "late_rate": 0.0442},
        },
        "descriptive": {
            "min_state_orders": 200,
            "by_state": [
                {"state": "ZZ", "orders": 201, "late_rate": 0.123},
                {"state": "AA", "orders": 1002, "late_rate": 0.045},
            ],
            "by_month": [
                {"month": 5, "orders": 500, "late_rate": 0.055},
                {"month": 6, "orders": 600, "late_rate": 0.044},
            ],
        },
        "limits": [
            "Stage 1 LightGBM adds 0.010 PR-AUC over logistic regression on the held-out test period (0.322 vs 0.312).",
            "The observed late rate shifted over time: 6.8% in train, 10.5% in validation, and 4.4% in test.",
            "Risk-band cutoffs come from assumed costs (1:5 false alarm to missed late) and were set in-sample on validation data (2345 orders).",
            "Data covers historical Brazilian e-commerce orders from 2016-09-15 to 2018-08-29; scores are predicted risk and not live carrier tracking.",
            "Route distance is computed from city-level centroids with a state-average fallback, not street-level addresses.",
        ],
    }


def _stub_meta():
    return {
        "states": ["RJ", "SP"],
        "cities_by_state": {"SP": ["sao paulo"], "RJ": ["rio de janeiro"]},
        "categories": ["health_beauty"],
        "payment_types": ["credit_card"],
        "ranges": {
            "est_days": {"min": 1.0, "max": 60.0},
            "n_items": {"min": 1.0, "max": 10.0},
            "n_sellers": {"min": 1.0, "max": 5.0},
            "total_price": {"min": 0.0, "max": 5000.0},
            "total_freight": {"min": 0.0, "max": 500.0},
            "carrier_days": {"min": 0.0, "max": 20.0},
            "approve_hours": {"min": 0.0, "max": 96.0},
        },
        "cutoffs": {"1": {"medium": 0.09, "high": 0.18}, "2": {"medium": 0.075, "high": 0.15}},
        "note": "Predicted risk from order details, not live tracking.",
    }


def _write_summary(path: Path, summary) -> Path:
    path.write_text(json.dumps(summary), encoding="utf-8")
    return path


def _run_model_app(summary_path: Path):
    st.cache_data.clear()
    with (
        patch.object(api_client, "get_meta", return_value=_stub_meta()),
        patch("app.ui.model_tab.SUMMARY_PATH", Path(summary_path)),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=20)
        at.session_state["active_tab"] = "Model"
        at.run()
    return at


def test_load_summary_missing_returns_none(tmp_path: Path):
    assert load_summary(tmp_path / "nope.json") is None


def test_model_table_html_emphasises_test_and_escapes():
    models = _summary()["models"]
    out = render_model_table_html(models)
    assert "10.1%" in out
    assert "0.211" in out
    assert "2.09x" in out
    assert "<strong>4.2%</strong>" in out
    assert "<strong>0.812</strong>" in out
    assert '<th scope="col">Test PR-AUC</th>' in out
    assert "<caption>" in out

    escaped = render_model_table_html(
        [dict(models[0], label="<script>x</script>")]
    )
    assert "<script>x</script>" not in escaped
    assert html.escape("<script>x</script>") in escaped


def test_calibration_and_band_and_limits_html():
    summary = _summary()
    cal = render_calibration_html(summary["calibration"])
    assert "later holdout slice of the validation part" in cal
    # headline numbers are the holdout values
    assert "0.1390" in cal
    assert "0.0380" in cal
    assert "0.1130" in cal
    assert "0.0330" in cal
    assert "4,341" in cal
    # in-sample numbers appear only under their own label, never as headline
    assert "In-sample on all validation" in cal
    assert "0.0834" in cal
    assert "0.0787" in cal

    bands = render_band_cutoffs_html(summary["bands"], summary["costs"])
    assert "9.0%" in bands
    assert "18.0%" in bands
    assert "7.5%" in bands
    assert "0.09000000000000001" not in bands
    assert "1 per false alarm vs 5 per missed late order" in bands
    assert "set in-sample on validation data" in bands

    limits = render_limits_html(["<b>x</b>", "plain"])
    assert "<li>&lt;b&gt;x&lt;/b&gt;</li>" in limits
    assert "<li>plain</li>" in limits


def test_monthly_lift_chart_recolours_with_palette():
    monthly = _summary()["monthly_lift"]
    light = json.dumps(build_monthly_lift_chart(monthly, get_palette("light")).to_dict())
    dark = json.dumps(build_monthly_lift_chart(monthly, get_palette("dark")).to_dict())
    assert light != dark
    assert "#4338CA" in light and "#0D6962" in light
    assert "#818CF8" in dark and "#2DD4BF" in dark
    assert "#818CF8" not in light


def test_model_tab_renders_every_number_from_file(tmp_path: Path):
    summary = _summary()
    path = _write_summary(tmp_path / "model_summary.json", summary)
    at = _run_model_app(path)
    assert not at.exception
    md = " ".join(m.value for m in at.markdown)

    # the model table matches the file exactly (no invented numbers)
    assert render_model_table_html(summary["models"]) in md
    assert "<strong>4.2%</strong>" in md
    assert "88.8" not in render_model_table_html(summary["models"])

    # calibration, bands, costs and period strip all come from the file
    assert "0.0380" in md
    assert "In-sample on all validation" in md
    assert "9.0%" in md
    assert "1 per false alarm vs 5 per missed late order" in md
    assert "2018-05-05 to 2018-08-29" in md
    assert "3,456 orders" in md
    assert html.escape(summary["limits"][0]) in md
    assert "Model summary file missing" not in md


def test_model_tab_empty_state_names_file_and_command(tmp_path: Path):
    missing = tmp_path / "model_summary.json"
    at = _run_model_app(missing)
    assert not at.exception
    md = " ".join(m.value for m in at.markdown)
    assert "Model summary file missing" in md
    assert "model_summary.json" in md
    assert "python -m src.summary" in md


def test_model_tab_escapes_dynamic_values(tmp_path: Path):
    summary = _summary()
    summary["limits"] = ["<script>alert(1)</script>"]
    summary["models"][0]["label"] = "<img src=x onerror=1>"
    path = _write_summary(tmp_path / "model_summary.json", summary)
    at = _run_model_app(path)
    assert not at.exception
    md = " ".join(m.value for m in at.markdown)
    assert "<script>alert(1)</script>" not in md
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in md
    assert "<img src=x onerror=1>" not in md
    assert "&lt;img src=x onerror=1&gt;" in md


def test_model_tab_has_no_raw_float_artifacts(tmp_path: Path):
    path = _write_summary(tmp_path / "model_summary.json", _summary())
    at = _run_model_app(path)
    assert not at.exception
    md = " ".join(m.value for m in at.markdown)
    assert "0.09000000000000001" not in md
    assert "0.18000000000000002" not in md
    assert "9.0%" in md
    assert "18.0%" in md


def test_model_tab_renders_under_dark_theme(tmp_path: Path):
    path = _write_summary(tmp_path / "model_summary.json", _summary())
    st.cache_data.clear()
    with (
        patch.object(api_client, "get_meta", return_value=_stub_meta()),
        patch("app.ui.model_tab.SUMMARY_PATH", Path(path)),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=20)
        at.session_state["active_tab"] = "Model"
        at.session_state["theme"] = "dark"
        at.run()
    assert not at.exception
    assert at.session_state["theme"] == "dark"
    md = " ".join(m.value for m in at.markdown)
    assert render_model_table_html(_summary()["models"]) in md
    assert "#121826" in md  # the dark surface token is injected into the CSS
