"""AppTest checks for the Streamlit dashboard shell and Score form (6.1-6.2)."""

from pathlib import Path
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest

from app import client as api_client

APP_PATH = str(Path(__file__).resolve().parent.parent / "app" / "dashboard.py")


def _stub_meta():
    return {
        "states": ["RJ", "SP"],
        "cities_by_state": {
            "SP": ["campinas", "sao paulo"],
            "RJ": ["niteroi", "rio de janeiro"],
        },
        "categories": ["bed_bath_table", "health_beauty"],
        "payment_types": ["boleto", "credit_card"],
        "ranges": {
            "est_days": {"min": 1.0, "max": 60.0},
            "n_items": {"min": 1.0, "max": 10.0},
            "n_sellers": {"min": 1.0, "max": 5.0},
            "total_price": {"min": 0.0, "max": 5000.0},
            "total_freight": {"min": 0.0, "max": 500.0},
            "total_weight_g": {"min": 0.0, "max": 30000.0},
            "total_volume_cm3": {"min": 0.0, "max": 200000.0},
            "installments": {"min": 0.0, "max": 24.0},
            "ship_limit_days": {"min": 0.0, "max": 30.0},
            "carrier_days": {"min": 0.0, "max": 20.0},
            "approve_hours": {"min": 0.0, "max": 96.0},
        },
        "cutoffs": {
            "1": {"medium": 0.08, "high": 0.16},
            "2": {"medium": 0.12, "high": 0.24},
        },
        "note": "Predicted risk from order details, not live tracking.",
    }


def _stub_stage1_response():
    return {
        "probability": 0.142,
        "risk": "Medium",
        "reasons": [
            "short estimated delivery window (raises risk)",
            "long distance (raises risk)",
            "same state route (lowers risk)",
        ],
        "stage": 1,
        "note": "Predicted risk from order details, not live tracking.",
    }


def _run_app(meta=None, predict_fn=None):
    st.cache_data.clear()
    meta_val = _stub_meta() if meta is None else meta
    with (
        patch.object(api_client, "get_meta", return_value=meta_val),
        patch.object(
            api_client,
            "predict_stage1",
            side_effect=predict_fn
            or (lambda _payload: _stub_stage1_response()),
        ),
    ):
        return AppTest.from_file(APP_PATH, default_timeout=10).run()


def test_app_shell_renders_tabs_and_footer():
    at = _run_app()
    assert not at.exception
    tab_labels = [t.label for t in at.tabs]
    assert tab_labels == ["Score", "Queue", "Model"]
    all_md = " ".join(m.value for m in at.markdown)
    assert "Delay Risk Scorer" in all_md
    assert "Model trained offline on the Olist public dataset." in all_md
    assert "Predicted risk, not live tracking." in all_md


def test_theme_toggle_flips_state_and_icon():
    st.cache_data.clear()
    with patch.object(api_client, "get_meta", return_value=_stub_meta()):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        assert not at.exception
        initial = at.session_state["theme"]
        assert initial in ("light", "dark")

        btn = at.button(key="theme_toggle")
        expected_before = (
            ":material/dark_mode:" if initial == "light" else ":material/light_mode:"
        )
        assert btn.icon == expected_before

        btn.click().run()
        assert not at.exception
        flipped = at.session_state["theme"]
        assert flipped != initial
        expected_after = (
            ":material/dark_mode:" if flipped == "light" else ":material/light_mode:"
        )
        assert at.button(key="theme_toggle").icon == expected_after


def test_form_options_and_city_filtering_follow_meta():
    meta = _stub_meta()
    # Include a state-code entry to verify the UI excludes it too.
    meta["cities_by_state"]["SP"] = ["campinas", "sao paulo", "sp"]
    st.cache_data.clear()
    with patch.object(api_client, "get_meta", return_value=meta):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        assert not at.exception
        # Options display full state names; the underlying values stay codes.
        assert at.selectbox(key="score_seller_state").options == [
            "Rio de Janeiro (RJ)",
            "Sao Paulo (SP)",
        ]
        assert at.selectbox(key="score_category").options == [
            "Not specified",
            "bed_bath_table",
            "health_beauty",
        ]
        assert at.selectbox(key="score_payment_type").options == [
            "Not specified",
            "boleto",
            "credit_card",
        ]
        seller_city = at.selectbox(key="score_seller_city")
        customer_city = at.selectbox(key="score_customer_city")
        assert seller_city.label == "City (optional)"
        assert customer_city.label == "City (optional)"
        assert seller_city.options == ["Use state average"]

        at.selectbox(key="score_seller_state").set_value("SP").run()
        sp_opts = at.selectbox(key="score_seller_city").options
        assert sp_opts == ["Use state average", "Campinas", "Sao Paulo"]
        assert all(o.upper() not in {"RJ", "SP"} for o in sp_opts)

        at.selectbox(key="score_seller_state").set_value("RJ").run()
        assert at.selectbox(key="score_seller_city").options == [
            "Use state average",
            "Niteroi",
            "Rio De Janeiro",
        ]


def test_state_select_keeps_code_value_with_name_format():
    st.cache_data.clear()
    with patch.object(api_client, "get_meta", return_value=_stub_meta()):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        assert not at.exception
        # Options display full state names sorted by name; values stay codes.
        assert at.selectbox(key="score_seller_state").options == [
            "Rio de Janeiro (RJ)",
            "Sao Paulo (SP)",
        ]
        at.selectbox(key="score_seller_state").set_value("SP").run()
        # Session state and payloads keep the two-letter code, not the label.
        assert at.session_state["score_seller_state"] == "SP"


def test_unreachable_api_shows_start_command():
    st.cache_data.clear()
    with patch.object(
        api_client, "get_meta", side_effect=api_client.ApiUnreachable("down")
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
    assert not at.exception
    all_md = " ".join(m.value for m in at.markdown)
    assert "python -m uvicorn app.api:app --port 8000" in all_md


def test_validation_messages_and_seller_rule():
    calls = []
    st.cache_data.clear()
    with (
        patch.object(api_client, "get_meta", return_value=_stub_meta()),
        patch.object(
            api_client,
            "predict_stage1",
            side_effect=lambda p: calls.append(p) or _stub_stage1_response(),
        ),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        at.button(key="score_submit").click().run()
        assert not at.exception
        assert not calls
        md_text = " ".join(m.value for m in at.markdown)
        assert "Estimated delivery days is required." in md_text
        assert "Item count is required." in md_text
        assert "Seller count is required." in md_text
        assert "Total price is required." in md_text
        assert "Total freight is required." in md_text
        assert "Seller state is required." in md_text
        assert "Customer state is required." in md_text
        assert "Purchase month is required." in md_text
        assert "Purchase weekday is required." in md_text
        assert "Purchase hour is required." in md_text

        at.number_input(key="score_n_items").set_value(1).run()
        at.number_input(key="score_n_sellers").set_value(2).run()
        md_text = " ".join(m.value for m in at.markdown)
        assert "Seller count cannot be greater than item count." in md_text


def test_valid_submit_sends_exact_stage1_payload_and_reset_clears():
    calls = []
    st.cache_data.clear()
    with (
        patch.object(api_client, "get_meta", return_value=_stub_meta()),
        patch.object(
            api_client,
            "predict_stage1",
            side_effect=lambda p: calls.append(p) or _stub_stage1_response(),
        ),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        at.number_input(key="score_total_price").set_value(120.5)
        at.number_input(key="score_total_freight").set_value(18.25)
        at.number_input(key="score_n_items").set_value(2)
        at.number_input(key="score_n_sellers").set_value(1)
        at.selectbox(key="score_seller_state").set_value("SP").run()
        at.selectbox(key="score_seller_city").set_value("sao paulo")
        at.selectbox(key="score_customer_state").set_value("RJ").run()
        # leave customer_city as "Use state average", category/payment/weight/etc. empty
        at.number_input(key="score_est_days").set_value(15.0)
        at.selectbox(key="score_purchase_month").set_value("November")
        at.selectbox(key="score_purchase_weekday").set_value("Friday")
        at.selectbox(key="score_purchase_hour").set_value(14)
        at.button(key="score_submit").click().run()

        assert not at.exception
        assert len(calls) == 1
        sent = calls[0]
        assert sent == {
            "est_days": 15.0,
            "n_items": 2,
            "n_sellers": 1,
            "total_price": 120.5,
            "total_freight": 18.25,
            "seller_state": "SP",
            "seller_city": "sao paulo",
            "customer_state": "RJ",
            "purchase_month": 11,
            "purchase_weekday": 4,
            "purchase_hour": 14,
        }
        assert "customer_city" not in sent
        assert "category" not in sent
        assert "payment_type" not in sent
        assert "carrier_days" not in sent
        assert "approve_hours" not in sent
        assert at.session_state["stage1_result"]["risk"] == "Medium"

        at.button(key="score_reset").click().run()
        assert not at.exception
        assert at.session_state["stage1_result"] is None
        assert at.session_state["score_submitted"] is False
        assert at.number_input(key="score_total_price").value is None
        assert at.selectbox(key="score_seller_state").value is None


def _stub_stage2_response():
    return {
        "probability": 0.194,
        "risk": "High",
        "reasons": [
            "slow carrier handoff (raises risk)",
            "long distance (raises risk)",
            "same state route (lowers risk)",
        ],
        "stage": 2,
        "note": "Predicted risk from order details, not live tracking.",
    }


def _fill_valid_stage1(at):
    at.number_input(key="score_total_price").set_value(120.5)
    at.number_input(key="score_total_freight").set_value(18.25)
    at.number_input(key="score_n_items").set_value(2)
    at.number_input(key="score_n_sellers").set_value(1)
    at.selectbox(key="score_seller_state").set_value("SP").run()
    at.selectbox(key="score_customer_state").set_value("RJ").run()
    at.number_input(key="score_est_days").set_value(15.0)
    at.selectbox(key="score_purchase_month").set_value("November")
    at.selectbox(key="score_purchase_weekday").set_value("Friday")
    at.selectbox(key="score_purchase_hour").set_value(14)


def test_results_panel_stage1_and_stage2_toggle():
    s1_calls = []
    s2_calls = []
    st.cache_data.clear()
    with (
        patch.object(api_client, "get_meta", return_value=_stub_meta()),
        patch.object(
            api_client,
            "predict_stage1",
            side_effect=lambda p: s1_calls.append(dict(p)) or _stub_stage1_response(),
        ),
        patch.object(
            api_client,
            "predict_stage2",
            side_effect=lambda p: s2_calls.append(dict(p)) or _stub_stage2_response(),
        ),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        _fill_valid_stage1(at)
        at.button(key="score_submit").click().run()
        assert not at.exception
        assert len(s1_calls) == 1
        assert "carrier_days" not in s1_calls[0]
        assert "approve_hours" not in s1_calls[0]
        assert not s2_calls

        md_text = " ".join(m.value for m in at.markdown)
        assert "At purchase" in md_text
        assert "14.2%" in md_text
        assert "aria-live=\"polite\"" in md_text
        assert "Predicted risk from order details, not live tracking." in md_text
        assert "After carrier handoff" not in md_text

        # Toggle Stage 2 on, enter only one field -> Stage 2 not called yet
        at.toggle(key="stage2_toggle").set_value(True).run()
        assert not s2_calls
        at.number_input(key="stage2_carrier_days").set_value(4.5).run()
        assert not s2_calls

        # Enter second field -> Stage 2 called and rendered
        at.number_input(key="stage2_approve_hours").set_value(12.0).run()
        assert not at.exception
        assert len(s2_calls) == 1
        assert s2_calls[0]["carrier_days"] == 4.5
        assert s2_calls[0]["approve_hours"] == 12.0
        md_text = " ".join(m.value for m in at.markdown)
        assert "After carrier handoff" in md_text
        assert "19.4%" in md_text
        assert "+5.2 pp vs Stage 1" in md_text

        # Toggle off -> hides Stage 2
        at.toggle(key="stage2_toggle").set_value(False).run()
        md_text = " ".join(m.value for m in at.markdown)
        assert "After carrier handoff" not in md_text


def test_api_error_shows_problems_panel():
    st.cache_data.clear()
    with (
        patch.object(api_client, "get_meta", return_value=_stub_meta()),
        patch.object(
            api_client,
            "predict_stage1",
            side_effect=api_client.ApiError(
                422, ["est_days is outside the expected range", "unknown category"]
            ),
        ),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        _fill_valid_stage1(at)
        at.button(key="score_submit").click().run()
        assert not at.exception
        md_text = " ".join(m.value for m in at.markdown)
        assert "HTTP 422" in md_text
        assert "est_days is outside the expected range" in md_text
        assert "unknown category" in md_text
        assert "Scoring failed" in md_text


def test_required_caption_and_no_silent_click_paths():
    st.cache_data.clear()
    with (
        patch.object(api_client, "get_meta", return_value=_stub_meta()),
        patch.object(
            api_client,
            "predict_stage1",
            side_effect=api_client.ApiUnreachable("down"),
        ),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        captions = [c.value for c in at.caption]
        assert "&#42; required" in captions
        # The caption must not start a markdown list ("* required" would render
        # as a bullet followed by the word "required").
        assert not any(c.lstrip().startswith("* ") for c in captions)

        # Invalid click -> summary line next to button + first invalid field + per-field error
        at.button(key="score_submit").click().run()
        assert not at.exception
        md_text = " ".join(m.value for m in at.markdown)
        assert "Complete 10 required fields to score this order" in md_text
        assert "first: Estimated delivery days" in md_text

        # Valid click when API is unreachable -> visible unreachable panel and button status
        _fill_valid_stage1(at)
        at.button(key="score_submit").click().run()
        assert not at.exception
        md_text = " ".join(m.value for m in at.markdown)
        assert "API unreachable" in md_text
        assert "python -m uvicorn app.api:app --port 8000" in md_text


def test_valid_click_shows_status_and_stage1_card():
    st.cache_data.clear()
    with (
        patch.object(api_client, "get_meta", return_value=_stub_meta()),
        patch.object(
            api_client,
            "predict_stage1",
            return_value=_stub_stage1_response(),
        ),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        _fill_valid_stage1(at)
        at.button(key="score_submit").click().run()
        assert not at.exception
        captions = [c.value for c in at.caption]
        assert any("Scored" in c for c in captions)
        md_text = " ".join(m.value for m in at.markdown)
        assert "At purchase" in md_text
        assert "14.2%" in md_text


def _meta_with_examples():
    meta = _stub_meta()
    meta["states"] = ["PR", "RJ", "RS", "SP"]
    meta["cities_by_state"] = {
        "PR": ["curitiba"],
        "RJ": ["rio de janeiro"],
        "RS": ["porto alegre"],
        "SP": ["campinas", "sao paulo"],
    }
    meta["categories"] = [
        "books_general_interest",
        "electronics",
        "furniture_mattress_and_upholstery",
    ]
    meta["payment_types"] = ["boleto", "credit_card", "debit_card"]
    meta["ranges"]["total_weight_g"] = {"min": 0.0, "max": 120000.0}
    meta["ranges"]["total_volume_cm3"] = {"min": 0.0, "max": 400000.0}
    return meta


def test_example_buttons_fill_form_and_stay_editable():
    st.cache_data.clear()
    with patch.object(api_client, "get_meta", return_value=_meta_with_examples()):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        assert not at.exception
        # Button 1: cross-state electronics (SP -> RJ)
        at.button(key="example_btn_1").click().run()
        assert not at.exception
        assert at.selectbox(key="score_seller_state").value == "SP"
        assert at.selectbox(key="score_customer_state").value == "RJ"
        assert "Sao Paulo" in at.selectbox(key="score_seller_city").options
        assert "Rio De Janeiro" in at.selectbox(key="score_customer_city").options
        assert at.session_state["stage2_carrier_days"] == 6.0
        assert at.session_state["stage2_approve_hours"] == 20.0
        # Fields stay editable after loading an example.
        at.number_input(key="score_est_days").set_value(30.0).run()
        assert at.number_input(key="score_est_days").value == 30.0


def test_example_buttons_hidden_when_csv_missing(tmp_path):
    st.cache_data.clear()
    missing = tmp_path / "missing.csv"
    with (
        patch.object(api_client, "get_meta", return_value=_meta_with_examples()),
        patch("app.examples.DEFAULT_SAMPLE_PATH", missing),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        assert not at.exception
        captions = " ".join(c.value for c in at.caption)
        assert "sample/sample_orders.csv" in captions
        assert not [b for b in at.button if b.key and b.key.startswith("example_btn_")]


def test_queue_tab_scores_filters_sorts_and_loads_into_score():
    st.cache_data.clear()
    with (
        patch.object(api_client, "get_meta", return_value=_meta_with_examples()),
        patch.object(
            api_client,
            "predict_stage1",
            return_value={
                "probability": 0.10,
                "risk": "Medium",
                "reasons": ["short window (raises risk)"],
                "stage": 1,
                "note": "Predicted risk.",
            },
        ),
        patch.object(
            api_client,
            "predict_stage2",
            return_value={
                "probability": 0.22,
                "risk": "High",
                "reasons": ["slow handoff (raises risk)"],
                "stage": 2,
                "note": "Predicted risk.",
            },
        ),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.session_state["active_tab"] = "Queue"
        at.run()
        assert not at.exception
        md_text = " ".join(m.value for m in at.markdown)
        assert "Orders scored" in md_text
        assert "High at Stage 2" in md_text
        assert "Sample orders (hand-written), scored by the API" in md_text

        # Filter to a non-matching term -> empty state
        at.text_input(key="queue_search").set_value("zzzz-no-match").run()
        md_text = " ".join(m.value for m in at.markdown)
        assert "No sample orders match" in md_text

        # Clear filter and load first order into Score tab
        at.text_input(key="queue_search").set_value("").run()
        at.button(key="queue_load_btn").click().run()
        assert not at.exception
        assert at.session_state["active_tab"] == "Score"
        assert at.info and "Loaded sample order" in at.info[0].value


def test_model_tab_renders_and_empty_state_names_command(tmp_path):
    st.cache_data.clear()
    missing = tmp_path / "model_summary.json"
    with (
        patch.object(api_client, "get_meta", return_value=_stub_meta()),
        patch("app.ui.model_tab.SUMMARY_PATH", missing),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.session_state["active_tab"] = "Model"
        at.run()
    assert not at.exception
    md = " ".join(m.value for m in at.markdown)
    assert "Model summary file missing" in md
    assert "model_summary.json" in md
    assert "python -m src.summary" in md
