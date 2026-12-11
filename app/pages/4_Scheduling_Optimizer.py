"""Page 4 - Scheduling optimizer lab: GA vs SA vs HC vs baselines."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.i18n import cols, prio, t
from app.ui_common import clock_widget, page_setup
from common.config import PRIORITIES, PRIORITY_COLORS
from optimization.algorithms import genetic_algorithm, hill_climbing, simulated_annealing
from optimization.baselines import fcfs, priority_queue
from optimization.problem import make_scenario

page_setup("Scheduling Optimizer", "⚙️")
clock_widget()

st.title(t("⚙️ Scheduling optimizer lab"))
st.caption(t("A crowded-shift snapshot built from real dataset rows: patients already waiting + "
             "pre-announced ambulance arrivals, 6 doctors with specialties, 2 resus + 3 ER rooms."))
st.latex(r"\min \; \sum_p w_p \cdot wait_p \;+\; 1000\sum_{p\in Crit}\max(0, wait_p-5)"
         r"\;+\; 20\sum_{p\in High}\max(0, wait_p-10)")
st.caption(t("w = 10 (Critical), 5 (High), 2 (Medium), 1 (Low). Specialty and room capacity are "
             "guaranteed by the decoder (hard constraints)."))

with st.sidebar:
    st.markdown(t("### Scenario"))
    seed = st.number_input(t("Scenario seed"), 0, 9999, 42)
    n_wait = st.slider(t("Patients already waiting"), 5, 40, 18)
    n_inc = st.slider(t("Incoming in next hour"), 0, 30, 12)
    st.markdown(t("### Budget"))
    budget = st.select_slider(t("Fitness evaluations"), [2000, 5000, 10000, 20000], 10000)

if st.button(t("🚀 Run all methods"), type="primary"):
    P = make_scenario(n_wait, n_inc, seed=int(seed))
    with st.spinner(t("Optimizing...")):
        out = {"FCFS": (fcfs(P), None), "Priority Queue": (priority_queue(P), None)}
        for r in [hill_climbing(P, max_evals=budget, seed=int(seed)),
                  simulated_annealing(P, max_evals=budget, seed=int(seed)),
                  genetic_algorithm(P, pop_size=60, generations=budget // 60, seed=int(seed))]:
            out[r.name] = (r.schedule, r)
    st.session_state.opt = (P, out)

if "opt" in st.session_state:
    P, out = st.session_state.opt
    rows = []
    for name, (sch, r) in out.items():
        s = P.summary(sch)
        rows.append({"Method": name, "Objective": round(s["objective"]),
                     "Weighted mean wait": round(s["weighted_mean_wait"], 1),
                     **{f"Wait {p}": round(s[f"mean_wait_{p}"], 1) for p in PRIORITIES},
                     "Critical violations": s["critical_violations"],
                     "Time (s)": round(r.time_s, 2) if r else 0.0})
    df = pd.DataFrame(rows)
    pq = df.loc[df.Method == "Priority Queue", "Objective"].item()
    df["vs PQ"] = [f"{100 * (1 - o / pq):+.1f}%" for o in df["Objective"]]
    shown = df.assign(Method=[t(m) for m in df["Method"]])
    shown = shown.rename(columns={f"Wait {p}": t("Wait {p}", p=prio(p)) for p in PRIORITIES})
    st.dataframe(cols(shown), hide_index=True, width="stretch")

    a, b = st.columns(2)
    with a:
        fig = go.Figure()
        for name in ["Hill Climbing", "Simulated Annealing", "Genetic Algorithm"]:
            r = out[name][1]
            fig.add_trace(go.Scatter(x=r.evals_axis, y=r.history, name=t(name), mode="lines"))
        for name in ["FCFS", "Priority Queue"]:
            fig.add_hline(y=out[name][0].cost, line_dash="dash", annotation_text=t(name))
        fig.update_layout(title=t("Convergence (best objective)"), yaxis_type="log", height=380,
                          xaxis_title=t("Fitness evaluations"), margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
    with b:
        long = df.melt(id_vars="Method", value_vars=[f"Wait {p}" for p in PRIORITIES],
                       var_name="Priority", value_name="Mean wait (min)")
        long["Priority"] = [prio(x.replace("Wait ", "")) for x in long["Priority"]]
        long["Method"] = [t(m) for m in long["Method"]]
        fig = px.bar(long, x="Priority", y="Mean wait (min)", color="Method", barmode="group",
                     height=380, title=t("Mean wait per priority"),
                     labels={"Priority": t("Priority"), "Mean wait (min)": t("Mean wait (min)"), "Method": t("Method")})
        fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")

    method = st.selectbox(t("Show schedule of"), list(out), index=len(out) - 1, format_func=t)
    plan = P.to_frame(out[method][0])
    plan["Start"] = pd.Timestamp("2026-01-01 08:00") + pd.to_timedelta(plan["start"], unit="m")
    plan["End"] = pd.Timestamp("2026-01-01 08:00") + pd.to_timedelta(plan["end"], unit="m")
    fig = px.timeline(plan, x_start="Start", x_end="End", y="doctor", color="priority",
                      color_discrete_map=PRIORITY_COLORS, hover_data=["patient", "room", "wait"],
                      height=360, title=t("{m} – schedule per doctor (08:00 = now)", m=t(method)))
    fig.update_yaxes(autorange="reversed", title="")
    st.plotly_chart(fig, width="stretch")
else:
    st.info(t("Choose a scenario in the sidebar and press **Run all methods**."))
