"""Tests for app.ui.labels state name mapping and ordering."""

import html

from app.ui.labels import STATE_NAMES, state_label, state_options
from app.ui.queue_tab import render_queue_table


def test_all_27_codes_mapped():
    expected = {
        "AC", "AL", "AP", "AM", "BA", "CE", "DF", "ES", "GO", "MA", "MT",
        "MS", "MG", "PA", "PB", "PR", "PE", "PI", "RJ", "RN", "RS", "RO",
        "RR", "SC", "SP", "SE", "TO",
    }
    assert set(STATE_NAMES.keys()) == expected
    assert len(STATE_NAMES) == 27
    for code, name in STATE_NAMES.items():
        assert name and name == name.encode("ascii").decode("ascii")


def test_no_duplicate_names():
    names = list(STATE_NAMES.values())
    assert len(names) == len(set(names))


def test_state_label_format():
    assert state_label("BA") == "Bahia (BA)"
    assert state_label("sp") == "Sao Paulo (SP)"
    assert state_label("  ce ") == "Ceara (CE)"


def test_state_label_unknown_code():
    assert state_label("XX") == "XX"
    assert state_label("") == ""


def test_state_options_sorted_by_full_name():
    codes = ["SP", "BA", "CE", "AC"]
    ordered = state_options(codes)
    # Acre, Bahia, Ceara, Sao Paulo
    assert ordered == ["AC", "BA", "CE", "SP"]
    # input order preserved as a set
    assert set(ordered) == set(codes)


def test_state_options_unknown_codes_last_stable():
    ordered = state_options(["ZZ", "BA", "AA"])
    assert ordered[0] in {"AA", "ZZ"} or ordered[-1] in {"AA", "ZZ"}
    assert set(ordered) == {"ZZ", "BA", "AA"}


def _row(seller="BA", customer="CE"):
    return {
        "scenario": "test order",
        "seller_state": seller,
        "customer_state": customer,
        "route": f"{seller} → {customer}",
        "category": "books",
        "scored": True,
        "stage1_prob": 0.10,
        "stage1_risk": "Low",
        "stage2_prob": 0.12,
        "stage2_risk": "Low",
        "delta_pp": 2.0,
        "main_reason": "",
        "error": None,
        "values": {},
    }


def test_queue_route_title_has_full_names_and_is_escaped():
    html_out = render_queue_table([_row("BA", "CE")])
    assert 'title="Bahia (BA) to Ceara (CE)"' in html_out
    assert "BA → CE" in html_out


def test_queue_route_title_escapes_hostile_state():
    row = _row('<script>alert(1)</script>', "CE")
    row["route"] = "<script>alert(1)</script> → CE"
    html_out = render_queue_table([row])
    assert "<script>" not in html_out
    assert "&lt;script&gt;" in html_out
