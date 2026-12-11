"""Smoke tests: every Streamlit page renders (and main buttons work) without exceptions."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent.parent / "app"
PAGES = ["Home.py"] + sorted(p.name for p in (APP / "pages").glob("*.py"))


def _path(name):
    return str(APP / name) if name == "Home.py" else str(APP / "pages" / name)


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = AppTest.from_file(_path(page), default_timeout=120).run()
    assert not at.exception, [e.message for e in at.exception]


def test_registration_predict_and_add():
    at = AppTest.from_file(_path("1_Patient_Registration.py"), default_timeout=120).run()
    at.selectbox[0].select("Septic shock").run()
    at.button[0].click().run()          # form submit -> predict
    assert not at.exception
    assert any("Critical" in m.value for m in at.markdown)
    add = [b for b in at.button if "Add to the live queue" in b.label][0]
    add.click().run()
    assert not at.exception
    assert any("added to the queue" in s.value for s in at.success)


def test_live_queue_optimize():
    at = AppTest.from_file(_path("2_Live_Queue.py"), default_timeout=120).run()
    [b for b in at.button if "Optimize" in b.label][0].click().run()
    assert not at.exception
    [b for b in at.button if "Start treatments" in b.label][0].click().run()
    assert not at.exception


def test_optimizer_page_runs():
    at = AppTest.from_file(_path("4_Scheduling_Optimizer.py"), default_timeout=180).run()
    [b for b in at.button if "Run all methods" in b.label][0].click().run()
    assert not at.exception


def test_simulation_page_runs():
    at = AppTest.from_file(_path("5_ED_Simulation.py"), default_timeout=180).run()
    at.sidebar.slider[0].set_value(4).run()   # 4 simulated hours -> fast test
    [b for b in at.button if "Run simulation" in b.label][0].click().run()
    assert not at.exception
