"""AppTest checks for the Streamlit dashboard shell (6.1)."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app" / "dashboard.py")


def test_app_shell_renders_tabs_and_footer():
    at = AppTest.from_file(APP_PATH, default_timeout=10).run()
    assert not at.exception
    tab_labels = [t.label for t in at.tabs]
    assert tab_labels == ["Score", "Queue", "Model"]
    all_md = " ".join(m.value for m in at.markdown)
    assert "Delay Risk Scorer" in all_md
    assert "Model trained offline on the Olist public dataset." in all_md
    assert "Predicted risk, not live tracking." in all_md


def test_theme_toggle_flips_state_and_icon():
    at = AppTest.from_file(APP_PATH, default_timeout=10).run()
    assert not at.exception
    initial = at.session_state["theme"]
    assert initial in ("light", "dark")

    btn = at.button(key="theme_toggle")
    expected_icon_before = (
        ":material/dark_mode:" if initial == "light" else ":material/light_mode:"
    )
    assert btn.icon == expected_icon_before

    btn.click().run()
    assert not at.exception
    flipped = at.session_state["theme"]
    assert flipped != initial

    btn_after = at.button(key="theme_toggle")
    expected_icon_after = (
        ":material/dark_mode:" if flipped == "light" else ":material/light_mode:"
    )
    assert btn_after.icon == expected_icon_after
