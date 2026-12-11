"""Uninformed and informed search, written from scratch.

All algorithms solve the same *multi-goal* problem:
    start node  ->  ANY node in ``goals`` (e.g. every available ER room).

Implemented:
    * BFS   - Breadth-First Search (uninformed, ignores edge weights,
              optimal only in number of hops).
    * UCS   - Uniform-Cost Search (uninformed, Dijkstra-like, optimal cost).
    * A*    - informed, f(n) = g(n) + h(n) with an admissible heuristic,
              optimal cost while expanding fewer nodes than UCS.
    * GBFS  - Greedy Best-First Search, f(n) = h(n) (bonus, NOT optimal) -
              shows why A* needs the g(n) term.

The goal test is done when a node is *expanded* (popped) for every algorithm,
so the "nodes expanded" metric is directly comparable.
"""
from __future__ import annotations

import heapq
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Iterable

import networkx as nx

from search.hospital_graph import ELEVATOR_COST, dist2d


@dataclass
class SearchResult:
    """Everything we want to compare between algorithms."""
    algorithm: str
    path: list[str]
    cost: float
    nodes_expanded: int
    expanded_order: list[str] = field(default_factory=list)
    max_frontier: int = 0
    time_ms: float = 0.0

    @property
    def found(self) -> bool:
        return bool(self.path)

    @property
    def goal(self) -> str | None:
        return self.path[-1] if self.path else None


def path_cost(G: nx.Graph, path: list[str]) -> float:
    return sum(G[u][v]["weight"] for u, v in zip(path, path[1:]))


def _reconstruct(parent: dict, node: str) -> list[str]:
    path = [node]
    while parent[node] is not None:
        node = parent[node]
        path.append(node)
    return path[::-1]


# --------------------------------------------------------------------------
# Heuristic
# --------------------------------------------------------------------------
def make_heuristic(G: nx.Graph, goals: Iterable[str]) -> Callable[[str], float]:
    """h(n) = min over goals of [ 2-D distance + ELEVATOR_COST * |floor diff| ].

    Admissible because every corridor edge costs >= its straight-line length
    (congestion factor >= 1) and changing one floor costs exactly
    ELEVATOR_COST, so no real path can be cheaper than this estimate.
    """
    goals = list(goals)
    cache: dict[str, float] = {}

    def h(n: str) -> float:
        if n not in cache:
            fn = G.nodes[n]["floor"]
            cache[n] = min(
                (dist2d(G, n, g) + ELEVATOR_COST * abs(fn - G.nodes[g]["floor"]) for g in goals),
                default=0.0)
        return cache[n]
    return h


# --------------------------------------------------------------------------
# BFS
# --------------------------------------------------------------------------
def bfs(G: nx.Graph, start: str, goals: Iterable[str]) -> SearchResult:
    """Breadth-first search with a FIFO queue (fewest hops, not cheapest)."""
    t0 = time.perf_counter()
    goals = set(goals)
    frontier = deque([start])
    parent = {start: None}
    expanded, order, max_f = 0, [], 1
    while frontier:
        node = frontier.popleft()
        expanded += 1
        order.append(node)
        if node in goals:
            p = _reconstruct(parent, node)
            return SearchResult("BFS", p, path_cost(G, p), expanded, order, max_f,
                                (time.perf_counter() - t0) * 1e3)
        for nb in sorted(G.neighbors(node)):  # sorted -> deterministic
            if nb not in parent:
                parent[nb] = node
                frontier.append(nb)
        max_f = max(max_f, len(frontier))
    return SearchResult("BFS", [], math.inf, expanded, order, max_f, (time.perf_counter() - t0) * 1e3)


# --------------------------------------------------------------------------
# Best-first family (UCS, A*, Greedy) share one implementation
# --------------------------------------------------------------------------
def _best_first(G, start, goals, name, f_fn) -> SearchResult:
    """Generic best-first graph search.

    ``f_fn(g, node)`` returns the priority.  A closed set prevents
    re-expansion; with a consistent heuristic the first time a node is
    popped its g-value is optimal.
    """
    t0 = time.perf_counter()
    goals = set(goals)
    g_cost = {start: 0.0}
    parent = {start: None}
    counter = 0  # tie-breaker keeps heap ordering deterministic
    frontier = [(f_fn(0.0, start), counter, start)]
    closed: set[str] = set()
    expanded, order, max_f = 0, [], 1
    while frontier:
        _, _, node = heapq.heappop(frontier)
        if node in closed:
            continue  # stale entry (a cheaper copy was already expanded)
        closed.add(node)
        expanded += 1
        order.append(node)
        if node in goals:
            p = _reconstruct(parent, node)
            return SearchResult(name, p, g_cost[node], expanded, order, max_f,
                                (time.perf_counter() - t0) * 1e3)
        for nb in G.neighbors(node):
            if nb in closed:
                continue
            new_g = g_cost[node] + G[node][nb]["weight"]
            if new_g < g_cost.get(nb, math.inf):
                g_cost[nb] = new_g
                parent[nb] = node
                counter += 1
                heapq.heappush(frontier, (f_fn(new_g, nb), counter, nb))
        max_f = max(max_f, len(frontier))
    return SearchResult(name, [], math.inf, expanded, order, max_f, (time.perf_counter() - t0) * 1e3)


def ucs(G: nx.Graph, start: str, goals: Iterable[str]) -> SearchResult:
    """Uniform-cost search: f(n) = g(n)."""
    return _best_first(G, start, goals, "UCS", lambda g, n: g)


def astar(G: nx.Graph, start: str, goals: Iterable[str]) -> SearchResult:
    """A* search: f(n) = g(n) + h(n)."""
    goals = list(goals)
    h = make_heuristic(G, goals)
    return _best_first(G, start, goals, "A*", lambda g, n: g + h(n))


def greedy(G: nx.Graph, start: str, goals: Iterable[str]) -> SearchResult:
    """Greedy best-first search: f(n) = h(n) (fast but not optimal)."""
    goals = list(goals)
    h = make_heuristic(G, goals)
    return _best_first(G, start, goals, "Greedy", lambda g, n: h(n))


ALGORITHMS = {"BFS": bfs, "UCS": ucs, "A*": astar, "Greedy": greedy}


def route_patient(G: nx.Graph, start: str, department_kind: str, algorithm: str = "A*") -> SearchResult:
    """Route a patient from ``start`` to the nearest AVAILABLE department."""
    from search.hospital_graph import goal_nodes
    goals = goal_nodes(G, department_kind, only_available=True)
    return ALGORITHMS[algorithm](G, start, goals)
