"""Page 3 - In-hospital routing: BFS vs UCS vs A* vs Greedy."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from app.ar_strings import HEURISTIC_EN
from app.i18n import cols, t
from app.ui_common import clock_widget, page_setup
from search.algorithms import ALGORITHMS
from search.hospital_graph import DEPARTMENT_KINDS, goal_nodes, is_available
from search.visualize import plotly_map

page_setup("Hospital Routing", "🗺️")
clock_widget()
G = st.session_state.graph

st.title(t("🗺️ In-hospital routing (search)"))
st.caption(t("The hospital is a weighted graph (3 floors, 2 elevator shafts). Each algorithm "
             "looks for the nearest AVAILABLE department of the requested type. "
             "Orange nodes = expanded by the algorithm, red line = final path."))

c1, c2, c3 = st.columns(3)
nodes = sorted(G.nodes)
start = c1.selectbox(t("Start"), nodes, index=nodes.index("Ambulance Bay"))
kind = c2.selectbox(t("Target department"), list(DEPARTMENT_KINDS), format_func=lambda k: t(DEPARTMENT_KINDS[k]),
                    index=list(DEPARTMENT_KINDS).index("neurology"))
algo = c3.radio(t("Show on map"), list(ALGORITHMS), index=2, horizontal=True)

with st.expander(t("🛏️ Department occupancy (make a unit full to force re-routing)")):
    depts = [n for n, d in G.nodes(data=True) if d["capacity"] > 0]
    occ_cols = st.columns(4)
    for k, n in enumerate(depts):
        d = G.nodes[n]
        d["occupied"] = occ_cols[k % 4].number_input(f"{n} (cap {d['capacity']})", 0, d["capacity"],
                                                 d["occupied"], key=f"occ_{n}")

goals = goal_nodes(G, kind)
if not goals:
    st.error(t("Every department of this type is full – no goal available."))
    st.stop()
st.markdown(t("**Available goals:** ") + ", ".join(goals))

results = {name: fn(G, start, goals) for name, fn in ALGORITHMS.items()}
ucs_cost = results["UCS"].cost
table = pd.DataFrame([{
    "Algorithm": r.algorithm, "Goal reached": r.goal, "Path cost": round(r.cost, 1),
    "Hops": len(r.path) - 1, "Nodes expanded": r.nodes_expanded, "Max frontier": r.max_frontier,
    "Time (ms)": round(r.time_ms, 3), "Optimal?": "✅" if abs(r.cost - ucs_cost) < 1e-6 else "❌"}
    for r in results.values()])
st.dataframe(cols(table), hide_index=True, width="stretch")

r = results[algo]
st.markdown(t("**{algo} path:** {path}", algo=algo.replace('*', chr(92) + '*'), path=' → '.join(r.path)))
st.plotly_chart(plotly_map(G, r, height=640), width="stretch")


with st.expander(t("ℹ️ How the heuristic works")):
    st.markdown(t(HEURISTIC_EN))
