"""Unit tests for the SEARCH module."""
import math
import random

import networkx as nx
import pytest

from search.algorithms import ALGORITHMS, astar, bfs, make_heuristic, path_cost, route_patient, ucs
from search.hospital_graph import (
    DEPARTMENT_KINDS,
    build_hospital_graph,
    department_for,
    goal_nodes,
    is_available,
)


@pytest.fixture
def G():
    return build_hospital_graph()


def tiny_graph():
    """A - B - D costs 1+1 (2 hops); A - C - E - D costs 1+1+1 but A-D direct costs 10."""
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


def test_worked_example_matches_slides():
    """The hand-solvable example on the slides: A* and UCS optimal, A* expands fewer, BFS/Greedy worse."""
    from search.worked_example import main
    import json
    from search.worked_example import OUT
    main()
    r = json.loads(OUT.read_text())["results"]
    assert r["A*"]["cost"] == r["UCS"]["cost"] == 45
    assert r["A*"]["expanded"] < r["UCS"]["expanded"]
    assert r["BFS"]["cost"] > 45 and r["Greedy"]["cost"] > 45
