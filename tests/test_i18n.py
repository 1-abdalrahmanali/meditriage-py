"""Language switch: every UI string has an Arabic translation, and every page renders in Arabic."""
import ast
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app.ar_strings import AR
from search.hospital_graph import DEPARTMENT_KINDS
from learning.predict import PRETTY

APP = Path(__file__).resolve().parent.parent / "app"
PAGES = ["Home.py"] + sorted(p.name for p in (APP / "pages").glob("*.py"))


def _t_literals():
    keys = set()
    for f in APP.rglob("*.py"):
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if (isinstance(n, ast.Call) and getattr(n.func, "id", None) == "t" and n.args
                    and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str)):
                keys.add(n.args[0].value)
    return keys


def test_every_string_is_translated():
    needed = _t_literals() | set(DEPARTMENT_KINDS.values()) | set(PRETTY.values())
    missing = sorted(k for k in needed if k not in AR)
    assert not missing, missing


def test_placeholders_match():
    import string
    for en, ar in AR.items():
        f = lambda s: {x[1] for x in string.Formatter().parse(s) if x[1]}
        assert f(en) == f(ar), en


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_in_arabic(page):
    path = str(APP / page) if page == "Home.py" else str(APP / "pages" / page)
    at = AppTest.from_file(path, default_timeout=120)
    at.session_state["lang"] = "ar"
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    assert any("؀" <= ch <= "ۿ" for el in at.title for ch in el.value)


def _ar(page):
    path = str(APP / page) if page == "Home.py" else str(APP / "pages" / page)
    at = AppTest.from_file(path, default_timeout=180)
    at.session_state["lang"] = "ar"
    return at.run()


def test_arabic_interactions():
    at = _ar("1_Patient_Registration.py")
    at.selectbox[0].select(AR["Septic shock"]).run()
    at.button[0].click().run()
    assert not at.exception
    assert any("حرجة" in m.value for m in at.markdown)
    [b for b in at.button if "ضيف المريض" in b.label][0].click().run()
    assert not at.exception

    at = _ar("2_Live_Queue.py")
    [b for b in at.button if "GA" in b.label][0].click().run()
    assert not at.exception

    at = _ar("4_Scheduling_Optimizer.py")
    [b for b in at.button if "شغّل كل الطرق" in b.label][0].click().run()
    assert not at.exception

    at = _ar("5_ED_Simulation.py")
    at.sidebar.slider[0].set_value(4).run()
    [b for b in at.button if "شغّل المحاكاة" in b.label][0].click().run()
    assert not at.exception
