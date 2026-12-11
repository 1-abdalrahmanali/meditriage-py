"""OPTIMIZATION experiment: FCFS vs Priority Queue vs HC vs SA vs GA.

Runs every method on several random ED snapshots (different seeds) and
saves tables + charts.

Run:  python -m optimization.compare
"""
from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.config import FIG_DIR, PRIORITIES, PRIORITY_COLORS, SEED, TABLE_DIR
from optimization.algorithms import genetic_algorithm, hill_climbing, simulated_annealing
from optimization.baselines import fcfs, priority_queue

SCENARIO_SEEDS = [SEED + k for k in range(6)]
BUDGET = 20000  # fitness evaluations for every meta-heuristic (fair comparison)

METHOD_COLORS = {"FCFS": "#9AA3AE", "Priority Queue": "#5B7DB1", "Hill Climbing": "#E3B505",
                 "Simulated Annealing": "#E8743B", "Genetic Algorithm": "#C8233C",
                 "Genetic Algorithm (seeded)": "#7A1426"}


def run_all_methods(P, seed=SEED):
    """Return {method name: (schedule, OptResult|None, runtime_s)}."""
    out = {}
    for name, fn in [("FCFS", fcfs), ("Priority Queue", priority_queue)]:
        t0 = time.perf_counter()
        out[name] = (fn(P), None, time.perf_counter() - t0)
    for res in [hill_climbing(P, max_evals=BUDGET, seed=seed),
                simulated_annealing(P, max_evals=BUDGET, seed=seed),
                genetic_algorithm(P, pop_size=80, generations=BUDGET // 80, seed=seed),
                genetic_algorithm(P, pop_size=80, generations=BUDGET // 80, seed=seed,
                                  seed_heuristic=True)]:
        out[res.name] = (res.schedule, res, res.time_s)
    return out


def main():
    from optimization.problem import make_scenario
    rows, first = [], None
    for s in SCENARIO_SEEDS:
        P = make_scenario(seed=s)
        results = run_all_methods(P, seed=s)
        if first is None:
            first = (P, results)
        for name, (sch, _, rt) in results.items():
            row = {"scenario_seed": s, "method": name, "runtime_s": rt, **P.summary(sch)}
            rows.append(row)
        print(f"scenario {s}: " + ", ".join(
            f"{n}={results[n][0].cost:,.0f}" for n in results))

    df = pd.DataFrame(rows)
    df.to_csv(TABLE_DIR / "optimization_runs.csv", index=False)
    order = list(METHOD_COLORS)
    cols = ["objective", "weighted_mean_wait", "mean_wait"] + [f"mean_wait_{p}" for p in PRIORITIES] + \
           ["max_wait_Critical", "critical_violations", "high_violations", "makespan", "runtime_s"]
    summ = df.groupby("method")[cols].mean().reindex(order)
    pq = summ.loc["Priority Queue", "objective"]
    summ["improvement_vs_PQ_pct"] = 100 * (1 - summ["objective"] / pq)
    summ = summ.round(2).reset_index()
    summ.to_csv(TABLE_DIR / "optimization_comparison.csv", index=False)
    print(summ.to_string(index=False))

    plot_convergence(*first)
    plot_wait_by_priority(summ)
    plot_gantt(first[0], first[1])
    plot_objective_box(df)


def plot_convergence(P, results):
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for name in ["Hill Climbing", "Simulated Annealing", "Genetic Algorithm",
                 "Genetic Algorithm (seeded)"]:
        r = results[name][1]
        ax.plot(r.evals_axis, r.history, label=f"{name} (best)", color=METHOD_COLORS[name], lw=2)
        if r.mean_history and "seeded" not in name:
            ax.plot(r.evals_axis, r.mean_history, ls=":", color=METHOD_COLORS[name], lw=1.2,
                    label="GA population mean")
    for name in ["FCFS", "Priority Queue"]:
        ax.axhline(results[name][0].cost, ls="--", color=METHOD_COLORS[name], lw=1.3,
                   label=f"{name} baseline")
    ax.set_yscale("log")
    ax.set_xlabel("Fitness evaluations")
    ax.set_ylabel("Objective (log scale, lower = better)")
    ax.set_title("Convergence on scenario 1 (30 patients, 6 doctors, 5 rooms)")
    ax.legend(fontsize=8, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "optimization_convergence.png", dpi=160)
    plt.close(fig)


def plot_wait_by_priority(summ):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    methods = summ["method"].tolist()
    x = np.arange(len(PRIORITIES))
    w = 0.8 / len(methods)
    for k, m in enumerate(methods):
        vals = [summ.loc[summ.method == m, f"mean_wait_{p}"].item() for p in PRIORITIES]
        ax.bar(x + (k - len(methods) / 2 + 0.5) * w, vals, w, label=m, color=METHOD_COLORS[m])
    ax.set_xticks(x, PRIORITIES)
    ax.set_ylabel("Mean waiting time (min)")
    ax.set_title("Mean waiting time per priority level (average of 6 scenarios)")
    ax.legend(fontsize=8, ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "optimization_wait_by_priority.png", dpi=160)
    plt.close(fig)


def plot_gantt(P, results):
    """Before (FCFS) / after (GA) schedule per doctor."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True)
    for ax, name in zip(axes, ["FCFS", "Genetic Algorithm"]):
        sch = results[name][0]
        for i, p in enumerate(P.patients):
            d = sch.doctor[i]
            ax.barh(d, P.service[i], left=sch.start[i], color=PRIORITY_COLORS[p.priority],
                    edgecolor="white", height=0.7)
            if p.priority == "Critical":
                ax.plot([p.arrival, sch.start[i]], [d, d], color="black", lw=1)
        ax.set_yticks(range(len(P.doctors)), [d.name for d in P.doctors], fontsize=8)
        s = P.summary(sch)
        ax.set_title(f"{name}: objective={sch.cost:,.0f}, weighted mean wait="
                     f"{s['weighted_mean_wait']:.1f} min, critical violations={s['critical_violations']}",
                     fontsize=10)
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=PRIORITY_COLORS[p]) for p in PRIORITIES]
    axes[1].set_xlabel("Minutes from now")
    fig.suptitle("Doctor schedules before (FCFS) and after optimization (GA)", fontsize=12)
    fig.legend(handles, PRIORITIES, ncol=4, fontsize=9, loc="lower center", frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG_DIR / "optimization_gantt.png", dpi=150)
    plt.close(fig)


def plot_objective_box(df):
    order = [m for m in METHOD_COLORS if m != "FCFS"]
    pq = df[df.method == "Priority Queue"].set_index("scenario_seed")["objective"]
    df = df.copy()
    df["impr"] = 100 * (1 - df["objective"] / df["scenario_seed"].map(pq))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    data = [df.loc[df.method == m, "impr"] for m in order]
    bp = ax.boxplot(data, tick_labels=[m.replace("Genetic Algorithm", "GA") for m in order],
                    patch_artist=True)
    for patch, m in zip(bp["boxes"], order):
        patch.set_facecolor(METHOD_COLORS[m])
        patch.set_alpha(0.75)
    ax.axhline(0, color="grey", lw=1)
    ax.set_ylabel("Objective improvement vs Priority Queue (%)")
    ax.set_title("Improvement over the heapq priority queue across 6 scenarios")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "optimization_improvement_box.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
