"""Shared helpers for every Streamlit page: state, clock, demo data, map plotting."""
from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import (
    DATASET_PATH,
    FIG_DIR,
    MODEL_PATH,
    PRIORITIES,
    PRIORITY_COLORS,
    PRIORITY_INDEX,
    TABLE_DIR,
    red_flags,
    required_specialty,
)
from optimization.problem import DEFAULT_DOCTORS, DEFAULT_ROOMS, sample_service_time
from search.algorithms import route_patient
from search.hospital_graph import (
    FLOOR_NAMES,
    build_hospital_graph,
    department_for,
    is_available,
)

PRIORITY_EMOJI = {"Low": "🟢", "Medium": "🟡", "High": "🟠", "Critical": "🔴"}

FLOOR_OFFSET = 70.0
KIND_COLORS = {
    "entrance": "#555555", "triage": "#555555", "corridor": "#BBBBBB", "elevator": "#7B61FF",
    "er_room": "#2E9D5B", "resus": "#C8233C", "trauma_bay": "#E8743B", "radiology": "#3B6FB6",
    "lab": "#3B6FB6", "cardiology": "#D04E8A", "neurology": "#8E5BD0", "or": "#A0522D",
    "icu": "#C8233C", "ward": "#6C8EAD",
}

CSS = """
<style>
.block-container {padding-top: 1.6rem;}
div[data-testid="stMetricValue"] {font-size: 1.7rem;}
.prio-badge {display:inline-block;padding:0.35rem 0.9rem;border-radius:0.5rem;color:white;
             font-weight:700;font-size:1.25rem;}
.alert-box {background:#FDECEE;border-left:6px solid #C8233C;padding:0.6rem 0.9rem;
            border-radius:0.3rem;margin-bottom:0.4rem;}
</style>
"""


def page_setup(title: str, icon: str = "🏥"):
    """Common page configuration, styling, model check, and session initialization."""
    st.set_page_config(page_title=f"MediTriage - {title}", page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    ensure_model()
    init_state()


def ensure_model():
    """Train the model on first launch if it is missing (takes ~40 s)."""
    if MODEL_PATH.exists():
        return
    with st.spinner("First launch: generating the dataset and training the model (~1 min)..."):
        if not DATASET_PATH.exists():
            from data.generate_dataset import main as gen
            gen()
        from learning.train import main as train
        train()


def badge(priority: str) -> str:
    return (f'<span class="prio-badge" style="background:{PRIORITY_COLORS[priority]}">'
            f'{PRIORITY_EMOJI[priority]} {priority}</span>')


# --------------------------------------------------------------------------
# Clock (real time + a demo offset so presenters can "fast-forward")
# --------------------------------------------------------------------------
def now() -> datetime:
    return datetime.now() + timedelta(minutes=st.session_state.get("clock_offset", 0.0))


def minutes_since(t: datetime) -> float:
    return (now() - t).total_seconds() / 60.0


# --------------------------------------------------------------------------
# Session state: queue, doctors, rooms, hospital graph
# --------------------------------------------------------------------------
@st.cache_resource
def _cached_model():
    from learning.predict import load_model
    return load_model()


def init_state():
    ss = st.session_state
    if "initialized" in ss:
        release_finished()
        return
    ss.initialized = True
    ss.clock_offset = 0.0
    ss.counter = 0
    ss.queue = []        # list of patient dicts
    ss.plan = None       # last optimizer plan (DataFrame)
    ss.graph = build_hospital_graph(seed=7, occupancy_rate=0.35)
    ss.doctors = [{"name": n, "specialties": sorted(s), "busy_until": None, "patient": None}
                  for n, s in DEFAULT_DOCTORS]
    ss.rooms = [{"name": n, "kind": k, "busy_until": None, "patient": None} for n, k in DEFAULT_ROOMS]
    ss.rng = np.random.default_rng(7)
    _load_demo_patients(8)


def _load_demo_patients(n: int):
    """Pre-fill the waiting room with real dataset rows so the demo is alive."""
    from learning.predict import predict
    df = pd.read_csv(DATASET_PATH).sample(n, random_state=11)
    preds = predict(df)
    for (_, row), p in zip(df.iterrows(), preds):
        r = row.to_dict()
        r["name"] = f"Demo patient {row['patient_id']}"
        add_patient(r, p, arrived_minutes_ago=float(st.session_state.rng.uniform(2, 70)), route=False)


def add_patient(features: dict, pred: dict, arrived_minutes_ago: float = 0.0, route: bool = True) -> dict:
    """Register a triaged patient in the live queue (+ optional A* routing)."""
    ss = st.session_state
    ss.counter += 1
    spec = required_specialty(features)
    dept = department_for(pred["priority"], spec)
    rec = {
        "id": f"MT-{ss.counter:03d}",
        "name": features.get("name") or f"Patient {ss.counter}",
        "age": int(features.get("age", 0)),
        "priority": pred["priority"],
        "confidence": pred["confidence"],
        "specialty": spec,
        "department": dept,
        "arrival": now() - timedelta(minutes=arrived_minutes_ago),
        "status": "Waiting",
        "doctor": None, "room": None, "start": None,
        "service_min": sample_service_time(pred["priority"], ss.rng),
        "red_flags": red_flags(features),
        "route": None, "route_cost": None,
    }
    if route:
        start = "Ambulance Bay" if features.get("arrived_by_ambulance") else "Triage Desk"
        res = route_patient(ss.graph, start, dept, "A*")
        if res.found:
            rec["route"], rec["route_cost"] = res.path, res.cost
    ss.queue.append(rec)
    return rec


def waiting_patients() -> list[dict]:
    return [p for p in st.session_state.queue if p["status"] == "Waiting"]


def sorted_queue() -> list[dict]:
    """Waiting patients in priority-queue order (priority desc, arrival asc)."""
    return sorted(waiting_patients(), key=lambda p: (-PRIORITY_INDEX[p["priority"]], p["arrival"]))


def release_finished():
    """Free doctors/rooms whose treatment has ended."""
    ss = st.session_state
    t = now()
    for res in ss.doctors + ss.rooms:
        if res["busy_until"] is not None and res["busy_until"] <= t:
            res["busy_until"], res["patient"] = None, None
    for p in ss.queue:
        if p["status"] == "In treatment" and p["start"] + timedelta(minutes=p["service_min"]) <= t:
            p["status"] = "Discharged"


def queue_frame(patients: list[dict]) -> pd.DataFrame:
    rows = []
    for k, p in enumerate(patients, 1):
        rows.append({"#": k, "ID": p["id"], "Name": p["name"], "Age": p["age"],
                     "Priority": f"{PRIORITY_EMOJI[p['priority']]} {p['priority']}",
                     "Confidence": f"{p['confidence']:.0%}", "Specialty": p["specialty"],
                     "Waiting (min)": round(minutes_since(p["arrival"]), 1),
                     "Red flags": len(p["red_flags"]), "Status": p["status"]})
    return pd.DataFrame(rows)


def clock_widget():
    """Sidebar clock with a fast-forward button for live demos."""
    with st.sidebar:
        st.markdown(f"### 🕒 {now():%H:%M}")
        c1, c2 = st.columns(2)
        if c1.button("+10 min", width="stretch"):
            st.session_state.clock_offset += 10
            st.rerun()
        if c2.button("+30 min", width="stretch"):
            st.session_state.clock_offset += 30
            st.rerun()
        st.caption("Fast-forward the ED clock during a demo.")
        waiting = waiting_patients()
        crit = sum(p["priority"] == "Critical" for p in waiting)
        st.metric("Waiting", len(waiting), help="Patients in the waiting room")
        if crit:
            st.error(f"🔴 {crit} critical patient(s) waiting!")


def plotly_map(G, result=None, height: int = 620) -> go.Figure:
    """Interactive 3-floor hospital map for the Streamlit dashboard."""
    P = {n: (d["x"], d["y"] + d["floor"] * FLOOR_OFFSET) for n, d in G.nodes(data=True)}
    fig = go.Figure()
    for f, name in FLOOR_NAMES.items():
        fig.add_shape(type="rect", x0=-8, x1=120, y0=f * FLOOR_OFFSET - 4,
                      y1=f * FLOOR_OFFSET + 54, fillcolor="#F4F6FA", line_width=0, layer="below")
        fig.add_annotation(x=-6, y=f * FLOOR_OFFSET + 51, text=name, showarrow=False,
                           xanchor="left", font=dict(size=11, color="#666"))
    ex, ey = [], []
    for u, v in G.edges():
        ex += [P[u][0], P[v][0], None]
        ey += [P[u][1], P[v][1], None]
    fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#C9CED6", width=1),
                             hoverinfo="skip", showlegend=False))
    explored = set(result.expanded_order) if result else set()
    xs, ys, colors, texts, labels, sizes = [], [], [], [], [], []
    for n, d in G.nodes(data=True):
        xs.append(P[n][0])
        ys.append(P[n][1])
        colors.append("#F2A541" if n in explored else KIND_COLORS.get(d["kind"], "#999"))
        cap = f"<br>Occupied {d['occupied']}/{d['capacity']}" if d["capacity"] else ""
        texts.append(f"<b>{n}</b><br>{d['kind']}{cap}")
        labels.append("" if d["kind"] == "corridor" else n)
        sizes.append(14 if d["capacity"] else 8)
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers+text", text=labels, textposition="top center",
                             textfont=dict(size=9), hovertext=texts, hoverinfo="text",
                             marker=dict(color=colors, size=sizes, line=dict(color="white", width=1)),
                             showlegend=False))
    if result and result.found:
        px_, py_ = zip(*[P[n] for n in result.path])
        fig.add_trace(go.Scatter(x=px_, y=py_, mode="lines+markers", name="Route",
                                 line=dict(color="#C8233C", width=4), marker=dict(size=7)))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"),
                      plot_bgcolor="white", legend=dict(orientation="h"))
    return fig


@st.cache_data
def load_table(name: str) -> pd.DataFrame | None:
    path = TABLE_DIR / name
    return pd.read_csv(path) if path.exists() else None


def figure_path(name: str) -> Path | None:
    p = FIG_DIR / name
    return p if p.exists() else None
