"""Hospital map modelled as a weighted graph (networkx is used ONLY as a data
structure; every search algorithm is written by hand in ``algorithms.py``).

* Nodes have (x, y) coordinates in metres, a floor number and a ``kind``.
* Department nodes also have a ``capacity`` and current ``occupied`` count,
  so the router can look for the nearest *available* department.
* Corridor edges cost = straight-line length x congestion factor (>= 1).
* Elevator edges cost ``ELEVATOR_COST`` per floor (waiting + ride time,
  expressed in "equivalent metres" of walking).

These two rules guarantee that our A* heuristic (2-D distance +
ELEVATOR_COST x |floor difference|) never over-estimates the true cost,
i.e. it is ADMISSIBLE (and also consistent).
"""
from __future__ import annotations

import math
import random

import networkx as nx

ELEVATOR_COST = 25.0  # equivalent metres per floor
FLOOR_NAMES = {0: "Ground floor", 1: "First floor", 2: "Second floor"}

# Department kinds that can be search goals -------------------------------
DEPARTMENT_KINDS = {
    "er_room": "ER treatment room",
    "resus": "Resuscitation room",
    "trauma_bay": "Trauma bay",
    "radiology": "Radiology (X-ray / CT)",
    "lab": "Laboratory",
    "cardiology": "Cardiology",
    "neurology": "Neurology / Stroke unit",
    "or": "Operating room",
    "icu": "Intensive care unit",
    "ward": "General ward",
}

# (name, floor, x, y, kind, capacity)
_NODES = [
    # ---------------- Ground floor (emergency department) ----------------
    ("Main Entrance", 0, 0, 30, "entrance", 0),
    ("Ambulance Bay", 0, 0, 8, "entrance", 0),
    ("Triage Desk", 0, 12, 30, "triage", 0),
    ("ER Hall", 0, 25, 30, "corridor", 0),
    ("ER Room 1", 0, 22, 44, "er_room", 1),
    ("ER Room 2", 0, 32, 44, "er_room", 1),
    ("ER Room 3", 0, 42, 44, "er_room", 1),
    ("Resus Room", 0, 14, 16, "resus", 2),
    ("Trauma Bay 1", 0, 26, 12, "trauma_bay", 1),
    ("Trauma Bay 2", 0, 36, 12, "trauma_bay", 1),
    ("G Corridor A", 0, 45, 30, "corridor", 0),
    ("G Corridor B", 0, 65, 30, "corridor", 0),
    ("G Corridor C", 0, 85, 30, "corridor", 0),
    ("G Corridor D", 0, 105, 30, "corridor", 0),
    ("Elevator A (G)", 0, 58, 40, "elevator", 0),
    ("Elevator B (G)", 0, 100, 18, "elevator", 0),
    ("X-Ray", 0, 68, 45, "radiology", 2),
    ("CT Scanner", 0, 82, 45, "radiology", 1),
    ("Laboratory", 0, 88, 14, "lab", 3),
    ("ER Room 4", 0, 110, 44, "er_room", 1),
    # ---------------- First floor (specialties + theatres) ----------------
    ("Elevator A (1)", 1, 58, 40, "elevator", 0),
    ("Elevator B (1)", 1, 100, 18, "elevator", 0),
    ("1F Corridor W", 1, 35, 30, "corridor", 0),
    ("1F Corridor M", 1, 62, 30, "corridor", 0),
    ("1F Corridor E", 1, 92, 30, "corridor", 0),
    ("Cardiology", 1, 28, 45, "cardiology", 2),
    ("Cath Lab", 1, 18, 30, "cardiology", 1),
    ("Neurology", 1, 88, 46, "neurology", 2),
    ("Stroke Unit", 1, 112, 44, "neurology", 2),
    ("Operating Room 1", 1, 76, 12, "or", 1),
    ("Operating Room 2", 1, 92, 10, "or", 1),
    # ---------------- Second floor (critical care + wards) ----------------
    ("Elevator A (2)", 2, 58, 40, "elevator", 0),
    ("Elevator B (2)", 2, 100, 18, "elevator", 0),
    ("2F Corridor W", 2, 35, 30, "corridor", 0),
    ("2F Corridor E", 2, 85, 30, "corridor", 0),
    ("ICU", 2, 25, 45, "icu", 4),
    ("Cardiac ICU", 2, 15, 22, "icu", 2),
    ("Ward A", 2, 75, 46, "ward", 10),
    ("Ward B", 2, 110, 40, "ward", 10),
]

# (u, v, congestion factor)
_EDGES = [
    # ground floor
    ("Main Entrance", "Triage Desk", 1.0), ("Ambulance Bay", "Resus Room", 1.0),
    ("Ambulance Bay", "Triage Desk", 1.1), ("Triage Desk", "ER Hall", 1.2),
    ("Triage Desk", "Resus Room", 1.0), ("ER Hall", "ER Room 1", 1.0),
    ("ER Hall", "ER Room 2", 1.0), ("ER Hall", "Trauma Bay 1", 1.0),
    ("Resus Room", "Trauma Bay 1", 1.0), ("Trauma Bay 1", "Trauma Bay 2", 1.0),
    ("ER Hall", "G Corridor A", 1.3), ("ER Room 2", "ER Room 3", 1.0),
    ("ER Room 3", "G Corridor A", 1.0), ("Trauma Bay 2", "G Corridor A", 1.1),
    ("G Corridor A", "Elevator A (G)", 1.0), ("G Corridor A", "G Corridor B", 1.4),
    ("Elevator A (G)", "G Corridor B", 1.0), ("G Corridor B", "X-Ray", 1.0),
    ("G Corridor B", "G Corridor C", 1.2), ("X-Ray", "CT Scanner", 1.0),
    ("G Corridor C", "CT Scanner", 1.0), ("G Corridor C", "Laboratory", 1.0),
    ("G Corridor C", "G Corridor D", 1.0), ("G Corridor D", "Elevator B (G)", 1.0),
    ("G Corridor D", "ER Room 4", 1.0), ("Laboratory", "Elevator B (G)", 1.0),
    # first floor
    ("Elevator A (1)", "1F Corridor M", 1.0), ("1F Corridor M", "1F Corridor W", 1.0),
    ("1F Corridor W", "Cardiology", 1.0), ("1F Corridor W", "Cath Lab", 1.0),
    ("Cardiology", "Cath Lab", 1.0), ("1F Corridor M", "Operating Room 1", 1.2),
    ("1F Corridor M", "1F Corridor E", 1.1), ("1F Corridor E", "Neurology", 1.0),
    ("1F Corridor E", "Elevator B (1)", 1.0), ("1F Corridor E", "Operating Room 2", 1.0),
    ("Neurology", "Stroke Unit", 1.0), ("Elevator B (1)", "Stroke Unit", 1.3),
    # second floor
    ("Elevator A (2)", "2F Corridor W", 1.0), ("2F Corridor W", "ICU", 1.0),
    ("2F Corridor W", "Cardiac ICU", 1.0), ("Elevator A (2)", "2F Corridor E", 1.0),
    ("2F Corridor E", "Ward A", 1.0), ("2F Corridor E", "Elevator B (2)", 1.0),
    ("Elevator B (2)", "Ward B", 1.0),
]


def build_hospital_graph(seed: int | None = None, occupancy_rate: float = 0.0) -> nx.Graph:
    """Build the hospital graph.

    Args:
        seed: random seed used only when ``occupancy_rate`` > 0.
        occupancy_rate: probability that each bed/slot of a department is
            already occupied (lets us simulate a busy hospital).
    """
    rng = random.Random(seed)
    G = nx.Graph()
    for name, floor, x, y, kind, cap in _NODES:
        occupied = sum(rng.random() < occupancy_rate for _ in range(cap)) if cap else 0
        G.add_node(name, floor=floor, x=float(x), y=float(y), kind=kind,
                   capacity=cap, occupied=occupied)
    for u, v, cong in _EDGES:
        # round UP so a corridor never costs less than its straight line (keeps h admissible)
        G.add_edge(u, v, weight=math.ceil(dist2d(G, u, v) * cong * 100) / 100, kind="corridor")
    # elevator shafts (A and B) connect consecutive floors
    for shaft in ("A", "B"):
        for f in (0, 1):
            u = f"Elevator {shaft} ({'G' if f == 0 else f})"
            v = f"Elevator {shaft} ({f + 1})"
            G.add_edge(u, v, weight=ELEVATOR_COST, kind="elevator")
    return G


def dist2d(G: nx.Graph, u: str, v: str) -> float:
    """Straight-line horizontal distance between two nodes (metres)."""
    a, b = G.nodes[u], G.nodes[v]
    return math.hypot(a["x"] - b["x"], a["y"] - b["y"])


def is_available(G: nx.Graph, node: str) -> bool:
    d = G.nodes[node]
    return d["capacity"] > 0 and d["occupied"] < d["capacity"]


def goal_nodes(G: nx.Graph, kind: str, only_available: bool = True) -> list[str]:
    """All nodes of a department kind (optionally only those with free capacity)."""
    return [n for n, d in G.nodes(data=True)
            if d["kind"] == kind and (not only_available or is_available(G, n))]


def department_for(priority: str, specialty: str) -> str:
    """Which department kind a triaged patient should be routed to."""
    if priority == "Critical":
        return {"Cardiology": "cardiology", "Neurology": "neurology"}.get(specialty, "resus")
    return {"General": "er_room", "Cardiology": "cardiology",
            "Trauma": "trauma_bay", "Neurology": "neurology"}[specialty]
