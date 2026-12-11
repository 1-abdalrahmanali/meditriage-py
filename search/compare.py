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
import numpy as np
import pandas as pd

from common.config import FIG_DIR, SEED, TABLE_DIR
from search.algorithms import ALGORITHMS
from search.hospital_graph import DEPARTMENT_KINDS, build_hospital_graph, goal_nodes
from search.visualize import draw_search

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
