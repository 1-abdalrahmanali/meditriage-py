"""Unified test suite for MediTriage (Data, Learning, Search, Optimization, Simulation, App)."""
from __future__ import annotations

import math
import random
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from config import FEATURES, PRIORITIES
from data.generate_dataset import generate, triage_rule
from learning.predict import explain, load_model, predict
from optimization.algorithms import (
    fcfs,
    genetic_algorithm,
    hill_climbing,
    order_crossover,
    priority_queue,
    simulated_annealing,
)
from optimization.problem import (
    CRITICAL_PENALTY,
    Doctor,
    Patient,
    Room,
    SchedulingProblem,
    make_scenario,
)
from search.algorithms import ALGORITHMS, astar, bfs, make_heuristic, path_cost, route_patient, ucs
from search.hospital_graph import (
    DEPARTMENT_KINDS,
    build_hospital_graph,
    department_for,
    goal_nodes,
    is_available,
)
from simulation.ed_simulation import EDSimulation, arrival_rate, poisson_arrivals


# ==========================================================================
# 1. Data & Learning
# ==========================================================================
def test_generator_reproducible_and_noisy():
    a, b = generate(500, seed=1), generate(500, seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert set(a["priority"]) == set(PRIORITIES)
    assert a[FEATURES].isna().any().any(), "dataset should contain missing values"


def test_triage_rule_extremes():
    base = dict(age=30, arrived_by_ambulance=0, heart_rate=80, systolic_bp=120, temperature=36.9,
                spo2=98, resp_rate=15, pain_level=1, consciousness=0, chest_pain=0,
                shortness_of_breath=0, fever=0, bleeding=0, trauma=0, abdominal_pain=0,
                headache=0, vomiting=0, dizziness=0, weakness_one_side=0)
    assert triage_rule(base) == 0
    assert triage_rule(dict(base, spo2=80)) == 3
    assert triage_rule(dict(base, consciousness=3)) == 3
    assert triage_rule(dict(base, chest_pain=1, age=60)) == 2
    assert triage_rule(dict(base, pain_level=6)) == 1


def test_model_predictions_and_override():
    b = load_model()
    assert 0 < b["critical_threshold"] < 1
    assert b["test_metrics"]["critical_recall"] >= 0.85
    crit = dict(age=70, heart_rate=150, systolic_bp=70, spo2=82, resp_rate=36, consciousness=2,
                temperature=37, diastolic_bp=40, pain_level=5)
    calm = dict(age=25, heart_rate=78, systolic_bp=120, spo2=99, resp_rate=14, consciousness=0,
                temperature=36.8, diastolic_bp=78, pain_level=1)
    p = predict([crit, calm])
    assert p[0]["priority"] == "Critical"
    assert p[1]["priority"] == "Low"
    assert abs(sum(p[0]["probabilities"].values()) - 1) < 1e-6
    ex = explain(crit)
    assert len(ex) > 0 and ex["impact"].iloc[0] > 0


# ==========================================================================
# 2. Searching
# ==========================================================================
@pytest.fixture
def G():
    return build_hospital_graph()


def tiny_graph():
    """A - B - D costs 1+1 (2 hops); A - D direct costs 10 (1 hop)."""
    g = nx.Graph()
    for n, (x, y) in {"A": (0, 0), "B": (1, 0), "C": (0, 1), "D": (2, 0)}.items():
        g.add_node(n, x=x, y=y, floor=0, kind="x", capacity=0, occupied=0)
    g.add_edge("A", "D", weight=10)
    g.add_edge("A", "B", weight=1)
    g.add_edge("B", "D", weight=1)
    g.add_edge("A", "C", weight=1)
    return g


def test_graph_is_connected(G):
    assert nx.is_connected(G)
    assert G.number_of_nodes() >= 35


def test_bfs_finds_fewest_hops_ucs_finds_cheapest():
    g = tiny_graph()
    b, u = bfs(g, "A", ["D"]), ucs(g, "A", ["D"])
    assert b.path == ["A", "D"] and b.cost == 10       # 1 hop but expensive
    assert u.path == ["A", "B", "D"] and u.cost == 2   # cheapest


def test_all_algorithms_return_valid_paths(G):
    goals = goal_nodes(G, "icu")
    for name, fn in ALGORITHMS.items():
        r = fn(G, "Main Entrance", goals)
        assert r.found, name
        assert r.path[0] == "Main Entrance" and r.path[-1] in goals
        for u, v in zip(r.path, r.path[1:]):
            assert G.has_edge(u, v)
        assert math.isclose(r.cost, path_cost(G, r.path))


def test_astar_matches_ucs_and_networkx_dijkstra(G):
    rng = random.Random(0)
    for _ in range(60):
        kind = rng.choice(list(DEPARTMENT_KINDS))
        start = rng.choice(list(G.nodes))
        goals = goal_nodes(G, kind)
        if start in goals:
            continue
        a, u = astar(G, start, goals), ucs(G, start, goals)
        ref = min(nx.dijkstra_path_length(G, start, g) for g in goals)
        assert math.isclose(a.cost, ref) and math.isclose(u.cost, ref)
        assert a.nodes_expanded <= u.nodes_expanded


def test_heuristic_is_admissible(G):
    goals = goal_nodes(G, "neurology")
    h = make_heuristic(G, goals)
    for n in G.nodes:
        true = min(nx.dijkstra_path_length(G, n, g) for g in goals)
        assert h(n) <= true + 1e-9, n


def test_heuristic_is_consistent(G):
    goals = goal_nodes(G, "radiology")
    h = make_heuristic(G, goals)
    for u, v, d in G.edges(data=True):
        assert h(u) <= d["weight"] + h(v) + 1e-9
        assert h(v) <= d["weight"] + h(u) + 1e-9


def test_full_department_is_skipped(G):
    G.nodes["Neurology"]["occupied"] = G.nodes["Neurology"]["capacity"]
    assert not is_available(G, "Neurology")
    r = route_patient(G, "Triage Desk", "neurology")
    assert r.goal == "Stroke Unit"


def test_no_goal_returns_not_found(G):
    r = astar(G, "Main Entrance", [])
    assert not r.found and r.cost == math.inf


def test_department_mapping():
    assert department_for("Critical", "General") == "resus"
    assert department_for("Critical", "Neurology") == "neurology"
    assert department_for("Low", "General") == "er_room"
    assert department_for("High", "Trauma") == "trauma_bay"


# ==========================================================================
# 3. Optimization
# ==========================================================================
@pytest.fixture(scope="module")
def P():
    return make_scenario(seed=42)


def check_feasible(P, sch):
    """Hard constraints: specialty, no doctor/room overlap, start >= arrival, resus for critical."""
    for i, p in enumerate(P.patients):
        assert p.specialty in P.doctors[sch.doctor[i]].specialties
        assert sch.start[i] >= p.arrival - 1e-9
        resus = [k for k, r in enumerate(P.rooms) if r.kind == "resus"]
        if p.priority == "Critical":
            assert P.rooms[sch.room[i]].kind == "resus"
        elif len(resus) >= 2:
            assert sch.room[i] != resus[-1], "last resus room is reserved for critical patients"
    for key, n in (("doctor", len(P.doctors)), ("room", len(P.rooms))):
        arr = getattr(sch, key)
        for r in range(n):
            idx = np.nonzero(arr == r)[0]
            iv = sorted((sch.start[i], sch.start[i] + P.service[i]) for i in idx)
            for (s1, e1), (s2, _) in zip(iv, iv[1:]):
                assert s2 >= e1 - 1e-9, f"overlap on {key} {r}"


def test_order_crossover_gives_permutation():
    rng = np.random.default_rng(0)
    for _ in range(50):
        a, b = rng.permutation(12), rng.permutation(12)
        c = order_crossover(a, b, rng)
        assert sorted(c.tolist()) == list(range(12))


def test_baselines_feasible(P):
    for fn in (fcfs, priority_queue):
        check_feasible(P, fn(P))


def test_priority_queue_beats_fcfs(P):
    assert priority_queue(P).cost < fcfs(P).cost


@pytest.mark.parametrize("algo", [
    lambda P: genetic_algorithm(P, pop_size=30, generations=40, seed=1),
    lambda P: hill_climbing(P, max_evals=1500, seed=1),
    lambda P: simulated_annealing(P, max_evals=1500, seed=1),
])
def test_metaheuristics_feasible_and_monotone(P, algo):
    res = algo(P)
    check_feasible(P, res.schedule)
    h = res.history
    assert all(b <= a + 1e-9 for a, b in zip(h, h[1:])), "best-so-far must never increase"
    assert np.isclose(res.schedule.cost, h[-1])


def test_seeded_ga_never_worse_than_priority_queue(P):
    res = genetic_algorithm(P, pop_size=30, generations=30, seed_heuristic=True, seed=3)
    assert res.schedule.cost <= priority_queue(P).cost + 1e-6


def test_ga_improves_on_priority_queue(P):
    res = genetic_algorithm(P, pop_size=60, generations=120, seed=42)
    assert res.schedule.cost < priority_queue(P).cost


def test_reproducible_with_seed(P):
    a = genetic_algorithm(P, pop_size=20, generations=15, seed=7).schedule.cost
    b = genetic_algorithm(P, pop_size=20, generations=15, seed=7).schedule.cost
    assert a == b


def test_critical_penalty_applied():
    pts = [Patient("c", "Critical", "General", 0.0, 10.0), Patient("l", "Low", "General", 0.0, 30.0)]
    P = SchedulingProblem(pts, [Doctor("d", frozenset({"General"}))],
                          [Room("R", "resus"), Room("G", "general")])
    good = P.decode([0, 1], [0, 0])  # critical first: waits 0
    bad = P.decode([1, 0], [0, 0])   # low first: critical waits 30 min
    assert good.cost == pytest.approx(1 * 10)
    assert bad.cost == pytest.approx(10 * 30 + CRITICAL_PENALTY * 25)


def test_specialty_without_doctor_raises():
    with pytest.raises(ValueError):
        SchedulingProblem([Patient("x", "Low", "Neurology", 0, 5)],
                          [Doctor("d", frozenset({"General"}))], [Room("G", "general")])


# ==========================================================================
# 4. Simulation
# ==========================================================================
def test_poisson_process_rate():
    rng = np.random.default_rng(0)
    counts = [len(poisson_arrivals(rng, 24 * 60)) for _ in range(30)]
    expected = sum(arrival_rate(m) for m in range(0, 24 * 60)) / 60
    assert abs(np.mean(counts) - expected) < 0.1 * expected


@pytest.mark.parametrize("policy", ["FCFS", "Priority Queue", "GA re-optimization"])
def test_simulation_serves_everyone_consistently(policy):
    base = EDSimulation(seed=5, hours=4, load_scale=3.0)  # busy enough to need re-planning
    sim = EDSimulation(policy=policy, seed=5, hours=4, patients=base.clone_patients()).run()
    log = sim.log()
    assert log["start"].notna().all(), "every patient must eventually be treated"
    assert (log["start"] >= log["arrival"] - 1e-9).all()
    for col in ("doctor", "room"):
        for _, g in log.groupby(col):
            g = g.sort_values("start")
            assert (g["start"].values[1:] >= g["end"].values[:-1] - 1e-9).all()
    k = sim.kpis()
    assert 0 <= k["doctor_utilization_pct"] <= 100
    if policy == "GA re-optimization":
        assert k["replans"] > 0


# ==========================================================================
# 5. Streamlit App
# ==========================================================================
APP = Path(__file__).resolve().parent.parent / "app"
PAGES = ["Home.py"] + sorted(p.name for p in (APP / "pages").glob("*.py"))


def _path(name: str) -> str:
    return str(APP / name) if name == "Home.py" else str(APP / "pages" / name)


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = AppTest.from_file(_path(page), default_timeout=120).run()
    assert not at.exception, [e.message for e in at.exception]


def test_registration_predict_and_add():
    at = AppTest.from_file(_path("1_Patient_Registration.py"), default_timeout=120).run()
    at.selectbox[0].select("Septic shock").run()
    at.button[0].click().run()          # form submit -> predict
    assert not at.exception
    assert any("Critical" in m.value for m in at.markdown)
    add = [b for b in at.button if "Add to the live queue" in b.label][0]
    add.click().run()
    assert not at.exception
    assert any("added to the queue" in s.value for s in at.success)


def test_live_queue_optimize():
    at = AppTest.from_file(_path("2_Live_Queue.py"), default_timeout=120).run()
    [b for b in at.button if "Optimize" in b.label][0].click().run()
    assert not at.exception
    [b for b in at.button if "Start treatments" in b.label][0].click().run()
    assert not at.exception


def test_optimizer_page_runs():
    at = AppTest.from_file(_path("4_Scheduling_Optimizer.py"), default_timeout=180).run()
    [b for b in at.button if "Run all methods" in b.label][0].click().run()
    assert not at.exception


def test_simulation_page_runs():
    at = AppTest.from_file(_path("5_ED_Simulation.py"), default_timeout=180).run()
    at.sidebar.slider[0].set_value(4).run()   # 4 simulated hours -> fast test
    [b for b in at.button if "Run simulation" in b.label][0].click().run()
    assert not at.exception
