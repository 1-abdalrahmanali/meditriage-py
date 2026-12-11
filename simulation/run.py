"""Run the ED-day simulation for every policy on several simulated days.

Run:  python -m simulation.run
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.config import FIG_DIR, PRIORITIES, PRIORITY_COLORS, SEED, TABLE_DIR
from simulation.ed_simulation import POLICIES, EDSimulation, arrival_rate

DAY_SEEDS = [SEED + k for k in range(6)]
POLICY_COLORS = {"FCFS": "#9AA3AE", "Priority Queue": "#5B7DB1",
                 "GA re-optimization": "#C8233C", "Priority Queue (oracle)": "#2E9D5B"}


def simulate_day(seed: int, load_scale: float = 1.4) -> dict[str, EDSimulation]:
    base = EDSimulation(seed=seed, load_scale=load_scale)
    sims = {}
    for pol in POLICIES:
        sims[pol] = EDSimulation(policy=pol, seed=seed, patients=base.clone_patients()).run()
    return sims


def main():
    rows, first = [], None
    for s in DAY_SEEDS:
        sims = simulate_day(s)
        if first is None:
            first = sims
        for pol, sim in sims.items():
            rows.append(sim.kpis())
        print(f"day seed {s}: {len(sims['FCFS'].patients)} patients, "
              f"GA replans={sims['GA re-optimization'].replans}")
    df = pd.DataFrame(rows)
    df.to_csv(TABLE_DIR / "simulation_runs.csv", index=False)
    summ = df.drop(columns=["seed"]).groupby("policy").mean().reindex(POLICIES).round(2).reset_index()
    summ.to_csv(TABLE_DIR / "simulation_comparison.csv", index=False)
    print(summ.to_string(index=False))

    # save the first day's detailed log for the dashboard / report
    ga = first["GA re-optimization"]
    ga.log().to_csv(TABLE_DIR / "simulation_day_log_GA.csv", index=False)
    pd.DataFrame(ga.snapshots).to_csv(TABLE_DIR / "simulation_day_snapshots_GA.csv", index=False)
    with open(TABLE_DIR / "simulation_events_GA.txt", "w") as f:
        f.write("\n".join(ga.events))

    plot_arrivals(first["FCFS"])
    plot_queue(first)
    plot_waits(summ)
    plot_utilization(first)


def plot_arrivals(sim, sim_scale=1.4):
    df = sim.log()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.hist(df["arrival"] / 60, bins=24, range=(0, 24), color="#7FA7D9", label="Simulated arrivals")
    hrs = np.linspace(0, 24, 200)
    ax.plot(hrs, [arrival_rate(h * 60, sim_scale) for h in hrs], color="#C8233C", lw=2, label="lambda(t) (patients/h)")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Patients per hour")
    ax.set_title(f"Non-homogeneous Poisson arrivals ({len(df)} patients in 24 h)")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "simulation_arrivals.png", dpi=160)
    plt.close(fig)


def plot_queue(sims):
    fig, ax = plt.subplots(figsize=(10, 4))
    for pol, sim in sims.items():
        snap = pd.DataFrame(sim.snapshots)
        ax.plot(snap["time"] / 60, snap["waiting"], label=pol, color=POLICY_COLORS[pol], lw=1.5)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Patients waiting")
    ax.set_title("Waiting-room size over the simulated day")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "simulation_queue.png", dpi=160)
    plt.close(fig)


def plot_waits(summ):
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(PRIORITIES))
    w = 0.8 / len(POLICIES)
    for k, pol in enumerate(POLICIES):
        vals = [summ.loc[summ.policy == pol, f"mean_wait_{p}"].item() for p in PRIORITIES]
        b = ax.bar(x + (k - len(POLICIES) / 2 + 0.5) * w, vals, w, label=pol, color=POLICY_COLORS[pol])
        ax.bar_label(b, fmt="%.0f", fontsize=7)
    ax.set_xticks(x, [f"{p} (true)" for p in PRIORITIES])
    ax.set_ylabel("Mean waiting time (min)")
    ax.set_title("Simulated ED: mean wait per TRUE priority (average of 6 days)")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "simulation_wait_by_priority.png", dpi=160)
    plt.close(fig)


def plot_utilization(sims):
    ut = sims["GA re-optimization"].utilization_by_doctor()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(ut["doctor"], ut["utilization_pct"], color="#3B6FB6")
    for y, v in enumerate(ut["utilization_pct"]):
        ax.text(v + 0.5, y, f"{v:.0f}%", va="center", fontsize=8)
    ax.set_xlabel("Utilization over the day (%)")
    ax.set_title("Doctor utilization (GA policy, day 1)")
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "simulation_doctor_utilization.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
