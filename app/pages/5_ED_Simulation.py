"""Page 5 - Simulated emergency-department day (Poisson arrivals)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.i18n import cols, prio, t
from app.ui_common import clock_widget, page_setup
from common.config import PRIORITIES, PRIORITY_COLORS
from simulation.ed_simulation import POLICIES, EDSimulation, arrival_rate

page_setup("ED Simulation", "⏱️")
clock_widget()

st.title(t("⏱️ Simulated emergency-department day"))
st.caption(t("Arrivals follow a non-homogeneous Poisson process; every patient is triaged by the ML "
             "model; the dispatch policy decides who is treated next. Same patients are replayed for "
             "every policy, so the comparison is fair."))

with st.sidebar:
    st.markdown(t("### Simulation settings"))
    seed = st.number_input(t("Day seed"), 0, 9999, 42)
    hours = st.slider(t("Hours to simulate"), 4, 24, 12)
    load = st.slider(t("Load (× base arrival rate)"), 0.6, 2.0, 1.4, 0.1)
    st.markdown(t("### What-if capacity"))
    n_doc = st.slider(t("Doctors"), 4, 8, 6)
    n_resus = st.slider(t("Resus rooms"), 1, 4, 2)
    n_gen = st.slider(t("General ER rooms"), 1, 6, 3)
    policies = st.multiselect(t("Policies"), POLICIES, default=POLICIES[:3], format_func=t)

if st.button(t("▶️ Run simulation"), type="primary", disabled=not policies):
    with st.spinner(t("Simulating...")):
        base = EDSimulation(seed=int(seed), hours=hours, load_scale=load)
        sims = {pol: EDSimulation(policy=pol, seed=int(seed), hours=hours, patients=base.clone_patients(),
                                  n_doctors=n_doc, n_resus=n_resus, n_general=n_gen).run()
                for pol in policies}
    st.session_state.sims = sims
    st.session_state.sim_hours = hours

if "sims" in st.session_state:
    sims = st.session_state.sims
    k = pd.DataFrame([s.kpis() for s in sims.values()])
    show = k[["policy", "patients", "mean_wait"] + [f"mean_wait_{p}" for p in PRIORITIES] +
             ["critical_within_5min_pct", "high_within_10min_pct", "doctor_utilization_pct", "replans"]]
    show = show.rename(columns={
        "policy": "Policy", "patients": "Patients", "mean_wait": "Mean wait",
        **{f"mean_wait_{p}": f"Wait {p}" for p in PRIORITIES},
        "critical_within_5min_pct": "Critical ≤5 min (%)", "high_within_10min_pct": "High ≤10 min (%)",
        "doctor_utilization_pct": "Doctor util. (%)", "replans": "GA re-plans"})
    show["Policy"] = [t(x) for x in show["Policy"]]
    show = show.rename(columns={f"Wait {p}": t("Wait {p}", p=prio(p)) for p in PRIORITIES})
    st.dataframe(cols(show.round(1)), hide_index=True, width="stretch")
    st.caption(t("Waiting times in minutes, grouped by the TRUE priority (so mis-triage is penalised)."))

    a, b = st.columns(2)
    with a:
        fig = go.Figure()
        for pol, sim in sims.items():
            snap = pd.DataFrame(sim.snapshots)
            fig.add_trace(go.Scatter(x=snap["time"] / 60, y=snap["waiting"], name=t(pol), mode="lines"))
        fig.update_layout(title=t("Waiting-room size"), xaxis_title=t("Hour"), height=360,
                          margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
    with b:
        log0 = next(iter(sims.values())).log()
        hrs = np.linspace(0, st.session_state.sim_hours, 100)
        fig = px.histogram(log0, x=log0["arrival"] / 60, nbins=st.session_state.sim_hours,
                           labels={"x": t("Hour")}, title=t("Poisson arrivals per hour"), height=360)
        fig.add_trace(go.Scatter(x=hrs, y=[arrival_rate(h * 60, load) for h in hrs], name="λ(t)",
                                 line=dict(color="#C8233C")))
        fig.update_layout(margin=dict(l=10, r=10, t=40, b=10), showlegend=False)
        st.plotly_chart(fig, width="stretch")

    st.subheader(t("🔁 Replay a moment of the day"))
    pol = st.selectbox(t("Policy"), list(sims), format_func=t)
    sim = sims[pol]
    log = sim.log()
    tm = st.slider(t("Time (minutes since start)"), 0, int(st.session_state.sim_hours * 60), 600 if
                   st.session_state.sim_hours >= 12 else 60, 5)
    waiting = log[(log["arrival"] <= tm) & ((log["start"].isna()) | (log["start"] > tm))]
    treating = log[(log["start"] <= tm) & (log["end"] > tm)]
    c1, c2, c3 = st.columns(3)
    c1.metric(t("Waiting"), len(waiting))
    c2.metric(t("In treatment"), len(treating))
    c3.metric(t("Critical waiting"), int((waiting["predicted"] == "Critical").sum()))
    d1, d2 = st.columns(2)
    d1.markdown(t("**Waiting room**"))
    wr = (waiting.assign(waited=tm - waiting["arrival"])[["patient", "predicted", "true", "specialty", "waited"]]
          .round(1).sort_values("waited", ascending=False))
    wr["predicted"] = [prio(x) for x in wr["predicted"]]
    wr["true"] = [prio(x) for x in wr["true"]]
    d1.dataframe(cols(wr), hide_index=True, width="stretch", height=260)
    d2.markdown(t("**Doctors**"))
    d2.dataframe(cols(pd.DataFrame([{"Doctor": d.name,
                                     "Treating": (treating.loc[treating.doctor == d.name, "patient"].tolist() or [t("— free —")])[0]}
                                    for d in sim.doctors])), hide_index=True, width="stretch")

    st.subheader(t("Doctor utilization"))
    ut = sim.utilization_by_doctor()
    st.plotly_chart(px.bar(ut, x="utilization_pct", y="doctor", orientation="h", height=280,
                           labels={"utilization_pct": "%", "doctor": ""}), width="stretch")
    if sim.events:
        with st.expander(t("Dynamic re-optimization log ({n} critical arrivals)", n=len(sim.events))):
            st.code("\n".join(sim.events))
else:
    st.info(t("Set the parameters in the sidebar and press **Run simulation**. "
              "Try 3 resus rooms to see how many more critical patients are seen within 5 minutes."))
