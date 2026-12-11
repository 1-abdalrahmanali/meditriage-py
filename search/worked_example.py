"""A small search problem taken from the real hospital graph, solved by hand-style tracing.

Used for the "worked example" slides of the presentation, and handy for studying:

    python -m search.worked_example

Problem: a patient stabilised in Trauma Bay 2 must move to an ER treatment room. ER Rooms 1 and 3
are occupied, so the only free goal is ER Room 2. We keep the 12 ground-floor places around them,
with the same edge costs as the full hospital (corridor length x congestion). To make it easy to solve
by hand, costs are rounded UP to whole metres and h is rounded DOWN, which keeps h admissible
(the app shows the exact decimals, e.g. 43.7 instead of 45). Then we run
BFS, UCS, Greedy and A*. For A* we also print every step: which node is expanded, with g, h, f,
and what is left in the frontier. The script writes results/tables/search_example.json (read by the slides).
"""
from __future__ import annotations

import heapq
import json
import math
from pathlib import Path

from search.algorithms import _best_first, bfs, make_heuristic
from search.hospital_graph import build_hospital_graph

NODES = {  # full name -> short label used on the slides
    "Trauma Bay 2": "T2", "Trauma Bay 1": "T1", "Resus Room": "RR", "Ambulance Bay": "AB",
    "Triage Desk": "TD", "ER Hall": "EH", "ER Room 1": "R1", "ER Room 2": "R2", "ER Room 3": "R3",
    "G Corridor A": "CA", "G Corridor B": "CB", "Elevator A (G)": "EL",
}
START, GOAL = "Trauma Bay 2", "ER Room 2"
OUT = Path(__file__).resolve().parent.parent / "results" / "tables" / "search_example.json"


def subgraph():
    G = build_hospital_graph().subgraph(NODES).copy()  # empty hospital: every department available
    for _, _, d in G.edges(data=True):
        d["weight"] = math.ceil(d["weight"])           # whole metres, rounded up
    exact_h = make_heuristic(G, [GOAL])
    h = {n: math.floor(exact_h(n)) for n in G}           # rounded down -> still admissible
    return G, h


def astar_trace(G, h, start, goals):
    """Same algorithm as search.algorithms._best_first with f = g + h, but records each step."""
    h = h.get
    goals = set(goals)
    g_cost, parent = {start: 0.0}, {start: None}
    counter = 0
    frontier = [(h(start), counter, start)]
    closed, steps = set(), []
    while frontier:
        f, _, node = heapq.heappop(frontier)
        if node in closed:
            continue
        closed.add(node)
        step = {"expand": node, "g": g_cost[node], "h": h(node), "f": g_cost[node] + h(node),
                "goal": node in goals}
        if node not in goals:
            for nb in G.neighbors(node):
                if nb in closed:
                    continue
                new_g = g_cost[node] + G[node][nb]["weight"]
                if new_g < g_cost.get(nb, math.inf):
                    g_cost[nb], parent[nb] = new_g, node
                    counter += 1
                    heapq.heappush(frontier, (new_g + h(nb), counter, nb))
        best = {}
        for fv, _, n in frontier:  # frontier after this step (cheapest copy of each node)
            if n not in closed and (n not in best or fv < best[n]):
                best[n] = fv
        step["frontier"] = sorted(([n, round(v)] for n, v in best.items()), key=lambda t: t[1])
        steps.append(step)
        if node in goals:
            break
    return steps


def main():
    G, h = subgraph()
    runs = {"BFS": bfs(G, START, [GOAL]),
            "UCS": _best_first(G, START, [GOAL], "UCS", lambda g, n: g),
            "A*": _best_first(G, START, [GOAL], "A*", lambda g, n: g + h[n]),
            "Greedy": _best_first(G, START, [GOAL], "Greedy", lambda g, n: h[n])}
    results = {name: {"path": r.path, "cost": round(r.cost), "hops": len(r.path) - 1,
                      "expanded": r.nodes_expanded, "order": r.expanded_order} for name, r in runs.items()}
    steps = astar_trace(G, h, START, [GOAL])
    assert [s["expand"] for s in steps] == results["A*"]["order"], "trace must match the real A*"
    data = {
        "start": START, "goal": GOAL, "labels": NODES,
        "nodes": [{"name": n, "label": NODES[n], "floor": d["floor"], "x": d["x"], "y": d["y"],
                   "h": h[n]} for n, d in G.nodes(data=True)],
        "edges": [{"u": u, "v": v, "w": d["weight"], "kind": d["kind"]} for u, v, d in G.edges(data=True)],
        "results": results,
        "astar_steps": [{**s, "g": round(s["g"]), "h": round(s["h"]), "f": round(s["f"])} for s in steps],
    }
    OUT.write_text(json.dumps(data, indent=2))

    lab = NODES
    print(f"Start {lab[START]} ({START}) -> goal {lab[GOAL]} ({GOAL})\n")
    print("h(n):", ", ".join(f"{lab[n['name']]}={n['h']}" for n in data["nodes"]))
    print("\nA* step by step")
    for i, s in enumerate(data["astar_steps"], 1):
        fr = "  ".join(f"{lab[n]}:{v}" for n, v in s["frontier"])
        print(f"{i:2d}. expand {lab[s['expand']]:3s} g={s['g']:3d} h={s['h']:3d} f={s['f']:3d}"
              f"{'  GOAL' if s['goal'] else ''}   frontier: {fr}")
    print()
    for name, r in results.items():
        print(f"{name:7s} cost={r['cost']:3d} hops={r['hops']} expanded={r['expanded']:2d}  "
              + " -> ".join(lab[n] for n in r["path"]))
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
