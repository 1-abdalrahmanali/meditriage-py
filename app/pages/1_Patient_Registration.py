"""Page 1 - Patient registration, instant AI triage with explanation, routing."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.express as px
import streamlit as st

from app.i18n import avpu, flag, gender, is_ar, prio, spec, t
from app.ui_common import add_patient, badge, clock_widget, page_setup
from common.clinical import red_flags, required_specialty
from common.config import CONSCIOUSNESS_LEVELS, PRIORITIES, PRIORITY_COLORS
from learning.predict import decision_path_rules, explain, predict
from search.hospital_graph import DEPARTMENT_KINDS, department_for
from search.visualize import plotly_map

page_setup("Patient Registration", "🩺")
clock_widget()

st.title(t("🩺 Patient registration & AI triage"))
st.caption(t("Enter the patient's data. The Random Forest predicts the priority instantly; "
             "a safety override flags Critical whenever P(Critical) is above the tuned threshold."))

PRESETS = {
    "— empty form —": {},
    "Minor injury (sprained ankle)": dict(age=24, gender="Female", heart_rate=84, systolic_bp=122,
        diastolic_bp=76, temperature=36.8, spo2=99, resp_rate=15, pain_level=4, consciousness="Alert",
        symptoms=["trauma"]),
    "Chest pain, 64-year-old": dict(age=64, gender="Male", ambulance=True, heart_rate=112, systolic_bp=158,
        diastolic_bp=95, temperature=37.0, spo2=94, resp_rate=22, pain_level=7, consciousness="Alert",
        symptoms=["chest_pain", "shortness_of_breath", "dizziness"]),
    "Septic shock": dict(age=71, gender="Female", ambulance=True, heart_rate=138, systolic_bp=78,
        diastolic_bp=45, temperature=39.8, spo2=89, resp_rate=30, pain_level=5, consciousness="Verbal",
        symptoms=["fever", "vomiting", "dizziness"]),
    "Stroke symptoms": dict(age=68, gender="Male", ambulance=True, heart_rate=92, systolic_bp=196,
        diastolic_bp=104, temperature=36.9, spo2=96, resp_rate=18, pain_level=3, consciousness="Verbal",
        symptoms=["weakness_one_side", "headache", "dizziness"]),
    "High fever child": dict(age=6, gender="Male", heart_rate=128, systolic_bp=104, diastolic_bp=64,
        temperature=39.4, spo2=96, resp_rate=26, pain_level=3, consciousness="Alert",
        symptoms=["fever", "vomiting"]),
}
SYMPTOM_LABELS = {
    "chest_pain": "Chest pain", "shortness_of_breath": "Shortness of breath", "fever": "Fever",
    "bleeding": "Bleeding", "trauma": "Trauma / injury", "abdominal_pain": "Abdominal pain",
    "headache": "Headache", "vomiting": "Vomiting", "dizziness": "Dizziness",
    "weakness_one_side": "One-sided weakness / facial droop",
}

preset_labels = {t(k): k for k in PRESETS}
preset = PRESETS[preset_labels[st.selectbox(t("Quick-fill example (for demos)"), list(preset_labels))]]
g = lambda k, d: preset.get(k, d)

with st.form("register"):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(t("**Patient**"))
        name = st.text_input(t("Full name"), value="")
        age = st.number_input(t("Age"), 0, 110, g("age", 35))
        sex_labels = [gender("Male"), gender("Female")]
        sex = st.radio(t("Gender"), sex_labels, horizontal=True,
                       index=0 if g("gender", "Male") == "Male" else 1)
        sex = "Male" if sex == sex_labels[0] else "Female"
        ambulance = st.checkbox(t("Arrived by ambulance"), value=g("ambulance", False))
        avpu_labels = [avpu(c) for c in CONSCIOUSNESS_LEVELS]
        consciousness = st.selectbox(t("Consciousness (AVPU)"), avpu_labels,
                                     index=CONSCIOUSNESS_LEVELS.index(g("consciousness", "Alert")))
        consciousness = CONSCIOUSNESS_LEVELS[avpu_labels.index(consciousness)]
    with c2:
        st.markdown(t("**Vital signs**"))
        hr = st.number_input(t("Heart rate (bpm)"), 20, 250, g("heart_rate", 80))
        sbp = st.number_input(t("Systolic BP (mmHg)"), 40, 260, g("systolic_bp", 120))
        dbp = st.number_input(t("Diastolic BP (mmHg)"), 20, 160, g("diastolic_bp", 78))
        temp = st.number_input(t("Temperature (°C)"), 33.0, 43.0, float(g("temperature", 36.9)), 0.1)
        spo2 = st.number_input(t("SpO2 (%)"), 50, 100, g("spo2", 98))
        rr = st.number_input(t("Respiratory rate (/min)"), 4, 60, g("resp_rate", 16))
    with c3:
        st.markdown(t("**Symptoms & pain**"))
        pain = st.slider(t("Pain level (0–10)"), 0, 10, g("pain_level", 2))
        symptoms = st.multiselect(t("Symptoms"), list(SYMPTOM_LABELS), default=g("symptoms", []),
                                  format_func=lambda k: t(SYMPTOM_LABELS[k]))
    submitted = st.form_submit_button(t("🔍 Predict priority"), type="primary", width="stretch")

if submitted:
    feats = dict(age=age, gender_male=int(sex == "Male"), arrived_by_ambulance=int(ambulance),
                 heart_rate=hr, systolic_bp=sbp, diastolic_bp=dbp, temperature=temp, spo2=spo2,
                 resp_rate=rr, pain_level=pain, consciousness=CONSCIOUSNESS_LEVELS.index(consciousness),
                 **{s: int(s in symptoms) for s in SYMPTOM_LABELS})
    st.session_state.last_feats = feats
    st.session_state.last_name = name

feats = st.session_state.get("last_feats")
if feats:
    pred = predict(feats)[0]
    specialty = required_specialty(feats)
    dept = department_for(pred["priority"], specialty)
    st.divider()
    a, b, c = st.columns([1.1, 1.3, 1.3])
    with a:
        st.markdown(t("#### Predicted priority"))
        st.markdown(badge(pred["priority"]), unsafe_allow_html=True)
        st.metric(t("Model confidence"), f"{pred['confidence']:.0%}")
        if pred["override"]:
            st.warning(t("⚠️ Safety override: P(Critical) exceeded the threshold, "
                         "so the patient is escalated to Critical."))
        st.markdown(t("**Specialty:** {s}  \n**Destination:** {d}", s=spec(specialty), d=t(DEPARTMENT_KINDS[dept])))
        flags = red_flags(feats)
        if flags:
            st.markdown(t("**Red flags:**") + "\n" + "\n".join(f"- {flag(f)}" for f in flags))
    with b:
        st.markdown(t("#### Class probabilities"))
        probs = pd.DataFrame({"Priority": PRIORITIES, "Probability": [pred["probabilities"][p] for p in PRIORITIES]})
        probs["Label"] = [prio(p) for p in PRIORITIES]
        fig = px.bar(probs, x="Probability", y="Label", orientation="h", color="Priority",
                     color_discrete_map=PRIORITY_COLORS, range_x=[0, 1], height=230,
                     labels={"Probability": t("Probability"), "Label": ""})
        fig.update_layout(showlegend=False, margin=dict(l=0, r=10, t=0, b=0))
        st.plotly_chart(fig, width="stretch")
    with c:
        st.markdown(t("#### Why? (features that drove the decision)"))
        ex = explain(feats)
        if len(ex):
            ex = ex.assign(feature=[t(f) for f in ex["feature"]])
            fig = px.bar(ex[::-1], x="impact", y="feature", orientation="h", height=230,
                         labels={"impact": t("Drop in probability if this were normal"), "feature": ""},
                         color_discrete_sequence=["#3B6FB6"])
            fig.update_layout(margin=dict(l=0, r=10, t=0, b=0))
            st.plotly_chart(fig, width="stretch")
        else:
            st.info(t("All values are normal – nothing pushes the priority up."))
    with st.expander(t("Decision Tree rules followed for this patient (interpretable model)")):
        st.code("\n".join(f"IF {r}" for r in decision_path_rules(feats)) or "(root)")

    if st.button(t("➕ Add to the live queue and route the patient (A*)"), type="primary"):
        feats_named = dict(feats, name=st.session_state.get("last_name") or None)
        rec = add_patient(feats_named, pred)
        st.success(t("{id} added to the queue as **{p}**.", id=rec['id'], p=prio(rec['priority'])))
        if rec["route"]:
            from search.algorithms import SearchResult
            st.markdown(t("**Route:** {r}  \nCost: {c} metre-equivalents",
                          r=' → '.join(rec['route']), c=f"{rec['route_cost']:.0f}"))
            st.plotly_chart(plotly_map(st.session_state.graph,
                                       SearchResult("A*", rec["route"], rec["route_cost"], 0), height=460),
                            width="stretch")
        else:
            st.error(t("No available department of that type right now – patient stays in the ER."))
        st.session_state.last_feats = None
