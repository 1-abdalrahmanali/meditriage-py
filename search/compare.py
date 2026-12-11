"""SEARCH experiment: compare BFS, UCS, A* and Greedy on many routing queries.

For each query we pick a random start (entrance, triage or a random room),
a random target department kind and a random hospital occupancy, then route
to the nearest AVAILABLE department with every algorithm.

Run:  python -m search.compare
"""
from __future__ import annotations

import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from config import FIG_DIR, SEED, TABLE_DIR
from search.algorithms import ALGORITHMS
from search.hospital_graph import (
    DEPARTMENT_KINDS,
    FLOOR_NAMES,
    build_hospital_graph,
    goal_nodes,
    is_available,
)

FLOOR_OFFSET = 70.0
KIND_COLORS = {
    "entrance": "#555555", "triage": "#555555", "corridor": "#BBBBBB", "elevator": "#7B61FF",
    "er_room": "#2E9D5B", "resus": "#C8233C", "trauma_bay": "#E8743B", "radiology": "#3B6FB6",
    "lab": "#3B6FB6", "cardiology": "#D04E8A", "neurology": "#8E5BD0", "or": "#A0522D",
    "icu": "#C8233C", "ward": "#6C8EAD",
}


def pos(G: nx.Graph) -> dict[str, tuple[float, float]]:
    """Plot position of every node (floors stacked vertically)."""
    return {n: (d["x"], d["y"] + d["floor"] * FLOOR_OFFSET) for n, d in G.nodes(data=True)}


def draw_search(G, result, ax=None, title=None):
    """Matplotlib figure: explored nodes (orange) + final path (red)."""
    P = pos(G)
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(10, 8))
    for f, name in FLOOR_NAMES.items():
        ax.add_patch(plt.Rectangle((-8, f * FLOOR_OFFSET - 4), 128, 58, fill=True,
                                   color="#F4F6FA", zorder=0))
        ax.text(-6, f * FLOOR_OFFSET + 50, name, fontsize=8, color="#666")
    for u, v, d in G.edges(data=True):
        style = ":" if d["kind"] == "elevator" else "-"
        ax.plot(*zip(P[u], P[v]), style, color="#C9CED6", lw=1, zorder=1)
    explored = set(result.expanded_order) if result else set()
    for n, d in G.nodes(data=True):
        c = "#F2A541" if n in explored else KIND_COLORS.get(d["kind"], "#999")
        size = 70 if d["capacity"] else 25
        edge = "black" if (d["capacity"] and not is_available(G, n)) else "white"
        ax.scatter(*P[n], s=size, color=c, edgecolors=edge, linewidths=1.2, zorder=3)
        if d["kind"] not in ("corridor",):
            ax.text(P[n][0], P[n][1] + 2.2, n, fontsize=5.5, ha="center", zorder=4)
    if result and result.found:
        xs, ys = zip(*[P[n] for n in result.path])
        ax.plot(xs, ys, color="#C8233C", lw=2.6, zorder=2)
        ax.scatter(*P[result.path[0]], s=120, marker="s", color="#222", zorder=5)
        ax.scatter(*P[result.path[-1]], s=160, marker="*", color="#C8233C", zorder=5)
    if title is None and result:
        title = f"{result.algorithm}: cost={result.cost:.1f}  expanded={result.nodes_expanded}"
    ax.set_title(title, fontsize=10)
    ax.set_aspect("equal")
    ax.axis("off")
    if own:
        fig.tight_layout()
        return fig
    return ax

N_QUERIES = 400
REPEATS_FOR_TIMING = 20


def run_experiment(n_queries: int = N_QUERIES, seed: int = SEED) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for q in range(n_queries):
        G = build_hospital_graph(seed=seed + q, occupancy_rate=rng.choice([0.0, 0.3, 0.6]))
        start = rng.choice(["Main Entrance", "Ambulance Bay", "Triage Desk",
                            rng.choice(list(G.nodes))])
        kind = rng.choice(list(DEPARTMENT_KINDS))
        goals = goal_nodes(G, kind)
        if not goals or start in goals:
            continue
        for name, fn in ALGORITHMS.items():
            res = fn(G, start, goals)
            # average several runs for a stable time measurement
            times = [fn(G, start, goals).time_ms for _ in range(REPEATS_FOR_TIMING)]
            rows.append({"query": q, "start": start, "target_kind": kind, "algorithm": name,
                         "goal_reached": res.goal, "path_cost": res.cost,
                         "path_hops": len(res.path) - 1, "nodes_expanded": res.nodes_expanded,
                         "max_frontier": res.max_frontier, "time_ms": float(np.median(times))})
    df = pd.DataFrame(rows)
    opt = df[df.algorithm == "UCS"].set_index("query")["path_cost"]
    df["optimal"] = np.isclose(df["path_cost"], df["query"].map(opt))
    df["extra_cost_pct"] = 100 * (df["path_cost"] / df["query"].map(opt) - 1)
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    order = list(ALGORITHMS)
    s = df.groupby("algorithm").agg(
        queries=("query", "count"),
        mean_path_cost=("path_cost", "mean"),
        mean_hops=("path_hops", "mean"),
        mean_nodes_expanded=("nodes_expanded", "mean"),
        mean_max_frontier=("max_frontier", "mean"),
        mean_time_ms=("time_ms", "mean"),
        optimal_rate_pct=("optimal", lambda x: 100 * x.mean()),
        mean_extra_cost_pct=("extra_cost_pct", "mean"),
    ).reindex(order)
    return s.round(3).reset_index()


def showcase():
    """One illustrative query drawn for every algorithm (2x2 grid)."""
    G = build_hospital_graph()
    # Make the closest neurology unit full so the router must think.
    G.nodes["Neurology"]["occupied"] = G.nodes["Neurology"]["capacity"]
    goals = goal_nodes(G, "neurology")
    fig, axes = plt.subplots(2, 2, figsize=(15, 13))
    for ax, (name, fn) in zip(axes.ravel(), ALGORITHMS.items()):
        res = fn(G, "Ambulance Bay", goals)
        draw_search(G, res, ax=ax, title=(
            f"{name}: cost={res.cost:.1f} m-eq, hops={len(res.path) - 1}, "
            f"expanded={res.nodes_expanded}"))
    fig.suptitle("Ambulance Bay -> nearest AVAILABLE neurology bed (Neurology is full)\n"
                 "orange = expanded nodes, red = final path", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "search_showcase.png", dpi=150)
    plt.close(fig)


def plot_summary(s: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    colors = ["#7FA7D9", "#3B6FB6", "#C8233C", "#E3B505"]
    for ax, col, title in zip(axes, ["mean_path_cost", "mean_nodes_expanded", "mean_time_ms"],
                              ["Mean path cost (lower = better)", "Mean nodes expanded",
                               "Mean time (ms)"]):
        bars = ax.bar(s["algorithm"], s[col], color=colors)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.2f}",
                    ha="center", va="bottom", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Search algorithm comparison over random routing queries", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "search_comparison.png", dpi=160)
    plt.close(fig)


def main():
    df = run_experiment()
    df.to_csv(TABLE_DIR / "search_runs.csv", index=False)
    s = summarize(df)
    s.to_csv(TABLE_DIR / "search_comparison.csv", index=False)
    print(s.to_string(index=False))
    plot_summary(s)
    showcase()


if __name__ == "__main__":
    main()
