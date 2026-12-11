"""Page 2 - Live priority queue, GA-optimized doctor/room assignment."""
import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.express as px
import streamlit as st

from app.ui_common import (
    clock_widget,
    minutes_since,
    now,
    page_setup,
    queue_frame,
    sorted_queue,
    waiting_patients,
)
from config import PRIORITY_COLORS
from optimization.algorithms import fcfs, genetic_algorithm, priority_queue
from optimization.problem import Doctor, Patient, Room, SchedulingProblem

page_setup("Live Queue", "📋")
clock_widget()
ss = st.session_state

st.title("📋 Live queue & optimized assignment")
st.caption("The heapq priority queue shows who is most urgent. The Genetic Algorithm plans the "
           "whole waiting room at once: which doctor and which room, in which order.")

q = sorted_queue()
st.subheader(f"Waiting room – {len(q)} patient(s)")
if q:
    st.dataframe(queue_frame(q), hide_index=True, width="stretch")
else:
    st.info("No one is waiting.")


def build_problem():
    """Translate the live state into a SchedulingProblem (times in minutes from now)."""
    wp = waiting_patients()
    pts = [Patient(p["id"], p["priority"], p["specialty"], -minutes_since(p["arrival"]), p["service_min"])
           for p in wp]

    def free_in(r):
        return max(0.0, (r["busy_until"] - now()).total_seconds() / 60) if r["busy_until"] else 0.0
    docs = [Doctor(d["name"], frozenset(d["specialties"]), free_in(d)) for d in ss.doctors]
    rooms = [Room(r["name"], r["kind"], free_in(r)) for r in ss.rooms]
    return wp, SchedulingProblem(pts, docs, rooms, now=0.0)


c1, c2, c3 = st.columns([1, 1, 1.4])
pop = c3.slider("GA population", 20, 120, 60, 10)
gens = c3.slider("GA generations", 20, 300, 120, 20)
if c1.button("🧬 Optimize assignments (GA)", type="primary", width="stretch", disabled=len(q) < 1):
    wp, P = build_problem()
    with st.spinner("Running GA vs baselines..."):
        res = genetic_algorithm(P, pop_size=pop, generations=gens, seed_heuristic=True)
        comp = []
        for name, sch in [("FCFS", fcfs(P)), ("Priority Queue", priority_queue(P)),
                          ("Genetic Algorithm", res.schedule)]:
            s = P.summary(sch)
            comp.append({"Method": name, "Objective": round(s["objective"]),
                         "Weighted mean wait": round(s["weighted_mean_wait"], 1),
                         "Critical violations": s["critical_violations"],
                         "High violations": s["high_violations"]})
    plan = P.to_frame(res.schedule)
    plan["planned_start_min"] = plan["start"].round(1)
    ss.plan = plan
    ss.plan_comp = pd.DataFrame(comp)
    ss.plan_hist = res.history

if c2.button("▶️ Start treatments due now", width="stretch", disabled=ss.get("plan") is None):
    started = 0
    by_id = {p["id"]: p for p in ss.queue}
    for _, row in ss.plan.sort_values("start").iterrows():
        p = by_id.get(row["patient"])
        doc = next(d for d in ss.doctors if d["name"] == row["doctor"])
        room = next(r for r in ss.rooms if r["name"] == row["room"])
        if p and p["status"] == "Waiting" and row["start"] <= 0.5 and doc["busy_until"] is None \
                and room["busy_until"] is None:
            end = now() + timedelta(minutes=p["service_min"])
            p.update(status="In treatment", doctor=doc["name"], room=room["name"], start=now())
            doc.update(busy_until=end, patient=p["id"])
            room.update(busy_until=end, patient=p["id"])
            started += 1
    if started:
        st.success(f"{started} treatment(s) started.")
    else:
        st.info("Nobody is due right now – use the sidebar clock to fast-forward, then re-optimize.")
    ss.plan = None

if ss.get("plan") is not None:
    st.subheader("Optimized plan")
    st.dataframe(ss.plan_comp, hide_index=True, width="stretch")
    plan = ss.plan
    show = plan[["patient", "priority", "specialty", "doctor", "room", "planned_start_min", "wait"]].copy()
    show["wait"] = show["wait"].round(1)
    st.dataframe(show.rename(columns={"wait": "expected total wait (min)"}), hide_index=True,
                 width="stretch")
    g = plan.copy()
    base = pd.Timestamp(now())
    g["Start"] = base + pd.to_timedelta(g["start"], unit="m")
    g["End"] = base + pd.to_timedelta(g["end"], unit="m")
    fig = px.timeline(g, x_start="Start", x_end="End", y="doctor", color="priority",
                      color_discrete_map=PRIORITY_COLORS, hover_data=["patient", "room"], height=360)
    fig.update_yaxes(autorange="reversed", title="")
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), title="Planned schedule (Gantt)")
    st.plotly_chart(fig, width="stretch")
    conv = px.line(pd.DataFrame({"generation": range(len(ss.plan_hist)), "best objective": ss.plan_hist}),
                   x="generation", y="best objective", height=230, title="GA convergence")
    conv.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(conv, width="stretch")

st.subheader("In treatment")
treat = [p for p in ss.queue if p["status"] == "In treatment"]
if treat:
    st.dataframe(pd.DataFrame([{
        "ID": p["id"], "Name": p["name"], "Priority": p["priority"], "Doctor": p["doctor"],
        "Room": p["room"], "Ends at": f"{p['start'] + timedelta(minutes=p['service_min']):%H:%M}"}
        for p in treat]), hide_index=True, width="stretch")
else:
    st.caption("No patient in treatment.")
