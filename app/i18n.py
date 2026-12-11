"""English / Arabic interface text.

Every visible string in the app goes through t("English text").  When the
user picks العربية in the sidebar, t() returns the Arabic translation from
ar_strings.AR (falls back to English if a string has no translation).
Keys are the English text itself, so the code stays readable.
"""
from __future__ import annotations

import re

import streamlit as st

from app.ar_strings import AR

LANGS = {"en": "English", "ar": "العربية"}

PRIORITY_AR = {"Low": "منخفضة", "Medium": "متوسطة", "High": "عالية", "Critical": "حرجة"}
SPECIALTY_AR = {"General": "باطنة عامة", "Cardiology": "قلب", "Neurology": "مخ وأعصاب", "Trauma": "حوادث وإصابات"}
STATUS_AR = {"Waiting": "منتظر", "In treatment": "تحت العلاج", "Discharged": "خرج"}
GENDER_AR = {"Male": "ذكر", "Female": "أنثى"}
AVPU_AR = {"Alert": "واعي (Alert)", "Verbal": "يستجيب للصوت (Verbal)",
           "Pain": "يستجيب للألم (Pain)", "Unresponsive": "لا يستجيب (Unresponsive)"}

# red flags come from common/clinical.py in English: translate by pattern
_FLAG_PATTERNS = [
    (r"Low oxygen saturation \(SpO2 (.+)\)", "انخفاض تشبع الأكسجين (SpO2 {0})"),
    (r"Abnormal heart rate \((.+) bpm\)", "نبض غير طبيعي ({0} نبضة/دقيقة)"),
    (r"Hypotension \(SBP (.+) mmHg\)", "هبوط في الضغط (الانقباضي {0} mmHg)"),
    (r"Severe hypertension \(SBP (.+) mmHg\)", "ارتفاع شديد في الضغط (الانقباضي {0} mmHg)"),
    (r"Abnormal respiratory rate \((.+)/min\)", "معدل تنفس غير طبيعي ({0}/دقيقة)"),
    (r"Abnormal temperature \((.+) C\)", "حرارة غير طبيعية ({0} °م)"),
    (r"Reduced consciousness \(AVPU below Alert\)", "انخفاض مستوى الوعي (أقل من Alert)"),
    (r"Severe pain \((.+)/10\)", "ألم شديد ({0}/10)"),
]


def lang() -> str:
    return st.session_state.get("lang", "en")


def is_ar() -> bool:
    return lang() == "ar"


def t(text: str, **kw) -> str:
    """Translate an English UI string; keyword arguments fill {placeholders}."""
    out = AR.get(text, text) if is_ar() else text
    return out.format(**kw) if kw else out


def _from(table: dict, value):
    return table.get(value, value) if is_ar() else value


def prio(p: str) -> str:
    return _from(PRIORITY_AR, p)


def spec(s: str) -> str:
    return _from(SPECIALTY_AR, s)


def status(s: str) -> str:
    return _from(STATUS_AR, s)


def gender(g: str) -> str:
    return _from(GENDER_AR, g)


def avpu(a: str) -> str:
    return _from(AVPU_AR, a)


def flag(f: str) -> str:
    if not is_ar():
        return f
    for pat, tpl in _FLAG_PATTERNS:
        m = re.fullmatch(pat, f)
        if m:
            return tpl.format(*m.groups())
    return f


def cols(df):
    """Translate a DataFrame's column headers."""
    return df.rename(columns={c: t(c) for c in df.columns}) if is_ar() else df


RTL_CSS = """
<style>
.block-container h1, .block-container h2, .block-container h3, .block-container h4,
[data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"],
[data-testid="stWidgetLabel"], [data-testid="stAlertContainer"], [data-testid="stMetricLabel"],
[data-testid="stSidebarUserContent"], [data-testid="stExpander"] summary, .alert-box {
  direction: rtl; text-align: right;
}
.block-container ul, .block-container ol, .block-container li {direction: rtl; text-align: right;}
[data-testid="stMarkdownContainer"] code, [data-testid="stCode"], .katex, .katex-display {
  direction: ltr; text-align: left; unicode-bidi: isolate;
}
.alert-box {border-left: none; border-right: 6px solid #C8233C;}
</style>
"""


def _set_lang():
    st.session_state.lang = "ar" if st.session_state._lang_widget == LANGS["ar"] else "en"
    st.query_params["lang"] = st.session_state.lang


def language_selector():
    """Sidebar switch. The choice is kept in session_state (survives page changes) and in the
    URL as ?lang=ar (survives a browser refresh)."""
    if "lang" not in st.session_state:
        st.session_state.lang = "ar" if st.query_params.get("lang") == "ar" else "en"
    if st.query_params.get("lang") != st.session_state.lang:
        st.query_params["lang"] = st.session_state.lang
    options = list(LANGS.values())
    st.sidebar.radio("🌐 Language / اللغة", options, index=0 if lang() == "en" else 1,
                     key="_lang_widget", on_change=_set_lang, horizontal=True)
    if is_ar():
        st.markdown(RTL_CSS, unsafe_allow_html=True)
