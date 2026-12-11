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
    plotly_map,
    queue_frame,
    sorted_queue,
    waiting_patients,
)
from config import MAX_WAIT, PRIORITIES, PRIORITY_COLORS

page_setup("Dashboard", "🏥")
clock_widget()
ss = st.session_state

st.title("🏥 MediTriage – Smart Patient Prioritization")
st.caption("AI-powered emergency department: **Learning** (triage classifier) · "
           "**Searching** (A\\* in-hospital routing) · **Optimization** (GA scheduling) · "
           "**Simulation** (Poisson arrivals)")

waiting = waiting_patients()
in_treat = [p for p in ss.queue if p["status"] == "In treatment"]
done = [p for p in ss.queue if p["status"] == "Discharged"]
free_docs = sum(d["busy_until"] is None for d in ss.doctors)
avg_wait = sum(minutes_since(p["arrival"]) for p in waiting) / max(len(waiting), 1)

c = st.columns(6)
c[0].metric("Waiting", len(waiting))
c[1].metric("Critical / High", f"{sum(p['priority'] == 'Critical' for p in waiting)} / "
                               f"{sum(p['priority'] == 'High' for p in waiting)}")
c[2].metric("In treatment", len(in_treat))
c[3].metric("Discharged", len(done))
c[4].metric("Free doctors", f"{free_docs}/{len(ss.doctors)}")
c[5].metric("Avg wait (min)", f"{avg_wait:.0f}")

# ---------------- alerts ------------------------------------------------------
alerts = [p for p in waiting if minutes_since(p["arrival"]) > MAX_WAIT[p["priority"]]
          and p["priority"] in ("Critical", "High")]
if alerts:
    st.subheader("🚨 High-priority alerts")
    for p in sorted(alerts, key=lambda p: -minutes_since(p["arrival"])):
        waited = f"{minutes_since(p['arrival']):.0f}"
        target = f"{MAX_WAIT[p['priority']]:.0f}"
        msg = f"({p['priority']}, {p['specialty']}) has waited <b>{waited} min</b> (target ≤ {target} min)."
        st.markdown(
            f'<div class="alert-box"><b>{PRIORITY_EMOJI[p["priority"]]} {p["id"]} – {p["name"]}</b> '
            f'{msg} {"; ".join(p["red_flags"][:2])}</div>', unsafe_allow_html=True)

left, right = st.columns([1.15, 1])
with left:
    st.subheader("📋 Live priority queue")
    q = sorted_queue()
    if q:
        st.dataframe(queue_frame(q), hide_index=True, width="stretch", height=330)
    else:
        st.info("The waiting room is empty. Register a patient from the sidebar pages.")
    st.subheader("👩‍⚕️ Doctor & room status")
    d1, d2 = st.columns(2)
    with d1:
        st.dataframe(pd.DataFrame([{
            "Doctor": d["name"], "Status": "🔴 Busy" if d["busy_until"] else "🟢 Free",
            "Patient": d["patient"] or "",
            "Free at": f"{d['busy_until']:%H:%M}" if d["busy_until"] else ""} for d in ss.doctors]),
            hide_index=True, width="stretch")
    with d2:
        st.dataframe(pd.DataFrame([{
            "Room": r["name"], "Type": r["kind"], "Status": "🔴 Busy" if r["busy_until"] else "🟢 Free",
            "Patient": r["patient"] or ""} for r in ss.rooms]),
            hide_index=True, width="stretch")

with right:
    st.subheader("🗺️ Hospital map")
    routed = [p for p in ss.queue if p.get("route")]
    last = routed[-1] if routed else None
    res = None
    if last:
        from search.algorithms import SearchResult
        res = SearchResult("A*", last["route"], last["route_cost"], 0)
        st.caption(f"Latest route: **{last['id']}** → {last['route'][-1]} "
                   f"(cost {last['route_cost']:.0f} m-eq) via A\\*")
    st.plotly_chart(plotly_map(ss.graph, res, height=470), width="stretch")

    st.subheader("📊 Queue composition")
    counts = pd.DataFrame({"Priority": PRIORITIES,
                           "Patients": [sum(p["priority"] == k for p in waiting) for k in PRIORITIES]})
    fig = px.bar(counts, x="Priority", y="Patients", color="Priority",
                 color_discrete_map=PRIORITY_COLORS, height=240)
    fig.update_layout(showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")

st.divider()
st.markdown("**Pages** (sidebar): 1 Patient Registration · 2 Live Queue & Assignment · 3 Hospital Routing · "
            "4 Scheduling Optimizer · 5 ED Simulation · 6 Results & Statistics")
st.caption(f"Clock: {now():%Y-%m-%d %H:%M} · Course CSC 2105 – Egyptian Chinese University")
