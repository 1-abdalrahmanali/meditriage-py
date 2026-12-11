"""MediTriage - live emergency-department dashboard (Streamlit entry point).

Launch with:   streamlit run app/Home.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import plotly.express as px
import streamlit as st

from app.ui_common import (
    PRIORITY_EMOJI,
    clock_widget,
    minutes_since,
    now,
    page_setup,
    queue_frame,
    sorted_queue,
    waiting_patients,
)
from app.i18n import cols, flag, prio, spec, t
from common.config import MAX_WAIT, PRIORITIES, PRIORITY_COLORS
from search.visualize import plotly_map

page_setup("Dashboard", "🏥")
clock_widget()
ss = st.session_state

st.title(t("🏥 MediTriage – Smart Patient Prioritization"))
st.caption(t("AI-powered emergency department: **Learning** (triage classifier) · "
             "**Searching** (A\\* in-hospital routing) · **Optimization** (GA scheduling) · "
             "**Simulation** (Poisson arrivals)"))

waiting = waiting_patients()
in_treat = [p for p in ss.queue if p["status"] == "In treatment"]
done = [p for p in ss.queue if p["status"] == "Discharged"]
free_docs = sum(d["busy_until"] is None for d in ss.doctors)
free_rooms = sum(r["busy_until"] is None for r in ss.rooms)
avg_wait = sum(minutes_since(p["arrival"]) for p in waiting) / max(len(waiting), 1)

c = st.columns(6)
c[0].metric(t("Waiting"), len(waiting))
c[1].metric(t("Critical / High"), f"{sum(p['priority'] == 'Critical' for p in waiting)} / "
                               f"{sum(p['priority'] == 'High' for p in waiting)}")
c[2].metric(t("In treatment"), len(in_treat))
c[3].metric(t("Discharged"), len(done))
c[4].metric(t("Free doctors"), f"{free_docs}/{len(ss.doctors)}")
c[5].metric(t("Avg wait (min)"), f"{avg_wait:.0f}")

# ---------------- alerts ------------------------------------------------------
alerts = [p for p in waiting if minutes_since(p["arrival"]) > MAX_WAIT[p["priority"]]
          and p["priority"] in ("Critical", "High")]
if alerts:
    st.subheader(t("🚨 High-priority alerts"))
    for p in sorted(alerts, key=lambda p: -minutes_since(p["arrival"])):
        msg = t("({priority}, {specialty}) has waited <b>{waited} min</b> (target ≤ {target} min).",
                priority=prio(p["priority"]), specialty=spec(p["specialty"]),
                waited=f'{minutes_since(p["arrival"]):.0f}', target=f'{MAX_WAIT[p["priority"]]:.0f}')
        st.markdown(
            f'<div class="alert-box"><b>{PRIORITY_EMOJI[p["priority"]]} {p["id"]} – {p["name"]}</b> '
            f'{msg} {"; ".join(flag(f) for f in p["red_flags"][:2])}</div>', unsafe_allow_html=True)

left, right = st.columns([1.15, 1])
with left:
    st.subheader(t("📋 Live priority queue"))
    q = sorted_queue()
    if q:
        st.dataframe(queue_frame(q), hide_index=True, width="stretch", height=330)
    else:
        st.info(t("The waiting room is empty. Register a patient from the sidebar pages."))
    st.subheader(t("👩‍⚕️ Doctor & room status"))
    d1, d2 = st.columns(2)
    with d1:
        st.dataframe(cols(pd.DataFrame([{
            "Doctor": d["name"], "Status": t("🔴 Busy") if d["busy_until"] else t("🟢 Free"),
            "Patient": d["patient"] or "",
            "Free at": f"{d['busy_until']:%H:%M}" if d["busy_until"] else ""} for d in ss.doctors])),
            hide_index=True, width="stretch")
    with d2:
        st.dataframe(cols(pd.DataFrame([{
            "Room": r["name"], "Type": r["kind"], "Status": t("🔴 Busy") if r["busy_until"] else t("🟢 Free"),
            "Patient": r["patient"] or ""} for r in ss.rooms])),
            hide_index=True, width="stretch")

with right:
    st.subheader(t("🗺️ Hospital map"))
    routed = [p for p in ss.queue if p.get("route")]
    last = routed[-1] if routed else None
    res = None
    if last:
        from search.algorithms import SearchResult
        res = SearchResult("A*", last["route"], last["route_cost"], 0)
        st.caption(t("Latest route: **{id}** → {dest} (cost {cost} m-eq) via A\\*",
                     id=last['id'], dest=last['route'][-1], cost=f"{last['route_cost']:.0f}"))
    st.plotly_chart(plotly_map(ss.graph, res, height=470), width="stretch")

    st.subheader(t("📊 Queue composition"))
    counts = pd.DataFrame({"Priority": PRIORITIES,
                           "Patients": [sum(p["priority"] == k for p in waiting) for k in PRIORITIES]})
    counts["Label"] = [prio(k) for k in PRIORITIES]
    fig = px.bar(counts, x="Label", y="Patients", color="Priority",
                 color_discrete_map=PRIORITY_COLORS, height=240,
                 labels={"Label": t("Priority"), "Patients": t("Patients")})
    fig.update_layout(showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")

st.divider()
st.markdown(t("**Pages** (sidebar): 1 Patient Registration · 2 Live Queue & Assignment · 3 Hospital Routing · "
              "4 Scheduling Optimizer · 5 ED Simulation · 6 Results & Statistics"))
st.caption(t("Clock: {clock} · Course CSC 2105 – Egyptian Chinese University", clock=f"{now():%Y-%m-%d %H:%M}"))
