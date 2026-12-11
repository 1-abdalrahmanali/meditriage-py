"""Console-based interface for MediTriage (no GUI).

Run with:
    python cli.py
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")

import pandas as pd
from tabulate import tabulate

from config import (
    CONSCIOUSNESS_LEVELS,
    PRIORITIES,
    RESULTS_DIR,
    SEED,
    SYMPTOMS,
    red_flags,
    required_specialty,
)
from learning.predict import decision_path_rules, explain, load_model, predict
from optimization.algorithms import (
    fcfs,
    genetic_algorithm,
    hill_climbing,
    priority_queue,
    simulated_annealing,
)
from optimization.problem import make_scenario
from search.algorithms import ALGORITHMS, route_patient
from search.hospital_graph import (
    DEPARTMENT_KINDS,
    FLOOR_NAMES,
    build_hospital_graph,
    department_for,
    goal_nodes,
)
from simulation.ed_simulation import EDSimulation

PRESETS = [
    ("Minor injury (sprained ankle)", {
        "age": 24, "gender_male": 0, "arrived_by_ambulance": 0,
        "heart_rate": 84, "systolic_bp": 122, "diastolic_bp": 76,
        "temperature": 36.8, "spo2": 99, "resp_rate": 15,
        "pain_level": 4, "consciousness": 0, "trauma": 1,
    }),
    ("Chest pain (64-year-old)", {
        "age": 64, "gender_male": 1, "arrived_by_ambulance": 1,
        "heart_rate": 112, "systolic_bp": 158, "diastolic_bp": 95,
        "temperature": 37.0, "spo2": 94, "resp_rate": 22,
        "pain_level": 7, "consciousness": 0,
        "chest_pain": 1, "shortness_of_breath": 1, "dizziness": 1,
    }),
    ("Septic shock", {
        "age": 71, "gender_male": 0, "arrived_by_ambulance": 1,
        "heart_rate": 138, "systolic_bp": 78, "diastolic_bp": 45,
        "temperature": 39.8, "spo2": 89, "resp_rate": 30,
        "pain_level": 5, "consciousness": 1,
        "fever": 1, "vomiting": 1, "dizziness": 1,
    }),
    ("Stroke symptoms", {
        "age": 68, "gender_male": 1, "arrived_by_ambulance": 1,
        "heart_rate": 92, "systolic_bp": 196, "diastolic_bp": 104,
        "temperature": 36.9, "spo2": 96, "resp_rate": 18,
        "pain_level": 3, "consciousness": 1,
        "weakness_one_side": 1, "headache": 1, "dizziness": 1,
    }),
    ("High fever child", {
        "age": 6, "gender_male": 1, "arrived_by_ambulance": 0,
        "heart_rate": 128, "systolic_bp": 104, "diastolic_bp": 64,
        "temperature": 39.4, "spo2": 96, "resp_rate": 26,
        "pain_level": 3, "consciousness": 0,
        "fever": 1, "vomiting": 1,
    }),
]


def _ask_int(prompt: str, default: int, low: int, high: int) -> int:
    while True:
        raw = input(f"{prompt} [{default}]: ").strip()
        if raw == "":
            return default
        try:
            val = int(raw)
            if low <= val <= high:
                return val
        except ValueError:
            pass
        print(f"Please enter an integer between {low} and {high}.")


def _ask_float(prompt: str, default: float, low: float, high: float) -> float:
    while True:
        raw = input(f"{prompt} [{default}]: ").strip()
        if raw == "":
            return default
        try:
            val = float(raw)
            if low <= val <= high:
                return val
        except ValueError:
            pass
        print(f"Please enter a number between {low} and {high}.")


def _ask_yes_no(prompt: str, default: bool = False) -> bool:
    hint = "Y/n" if default else "y/N"
    while True:
        raw = input(f"{prompt} [{hint}]: ").strip().lower()
        if raw == "":
            return default
        if raw in ("y", "yes"):
            return True
        if raw in ("n", "no"):
            return False
        print("Please answer y or n.")


def _read_custom_patient() -> dict:
    print("\nEnter patient information (press Enter to accept default):")
    patient = {
        "age": _ask_int("Age", 45, 0, 120),
        "gender_male": 1 if _ask_yes_no("Male?", True) else 0,
        "arrived_by_ambulance": 1 if _ask_yes_no("Arrived by ambulance?", False) else 0,
        "heart_rate": _ask_float("Heart rate (bpm)", 85.0, 20.0, 250.0),
        "systolic_bp": _ask_float("Systolic BP (mmHg)", 120.0, 40.0, 260.0),
        "diastolic_bp": _ask_float("Diastolic BP (mmHg)", 80.0, 20.0, 160.0),
        "temperature": _ask_float("Temperature (C)", 37.0, 30.0, 44.0),
        "spo2": _ask_float("SpO2 (%)", 98.0, 40.0, 100.0),
        "resp_rate": _ask_float("Respiratory rate (/min)", 16.0, 4.0, 60.0),
        "pain_level": _ask_int("Pain level (0-10)", 2, 0, 10),
    }
    print("Consciousness (AVPU):", ", ".join(f"{i}={n}" for i, n in enumerate(CONSCIOUSNESS_LEVELS)))
    patient["consciousness"] = _ask_int("Consciousness level", 0, 0, len(CONSCIOUSNESS_LEVELS) - 1)
    for sym in SYMPTOMS:
        patient[sym] = 1 if _ask_yes_no(f"Symptom - {sym.replace('_', ' ')}?", False) else 0
    return patient


def triage_menu():
    print("\n--- 1. Patient Triage, Safety Override & XAI ---")
    for idx, (label, _) in enumerate(PRESETS, start=1):
        print(f"  {idx}. Preset: {label}")
    print("  6. Enter patient vitals manually")
    choice = _ask_int("Choose option", 3, 1, 6)

    if choice <= len(PRESETS):
        label, raw = PRESETS[choice - 1]
        patient = dict(raw)
        print(f"\nLoaded preset: {label}")
    else:
        patient = _read_custom_patient()

    bundle = load_model()
    res = predict(patient)[0]
    spec = required_specialty(patient)
    dept = department_for(res["priority"], spec)

    print(f"\nPredicted Priority : {res['priority']} (confidence: {res['confidence']:.1%})")
    print(f"Safety Override    : {'YES (escalated at P(Critical) >= ' + str(bundle['critical_threshold']) + ')' if res['override'] else 'No'}")
    print("Class Probabilities:", ", ".join(f"{p}={res['probabilities'][p]:.1%}" for p in PRIORITIES))
    print(f"Specialty / Dept   : {spec} -> {DEPARTMENT_KINDS[dept]}")

    flags = red_flags(patient)
    print("\nClinical Red Flags:")
    if flags:
        for f in flags:
            print(f"  [!] {f}")
    else:
        print("  None detected.")

    print("\nExplainable AI - What-If-Normal Counterfactuals:")
    exp = explain(patient, top_k=5)
    if exp.empty:
        print("  All provided vitals are near normal reference values.")
    else:
        print(tabulate(exp.round(4), headers="keys", tablefmt="simple", showindex=False))

    print("\nDecision Tree IF-THEN Rule Path:")
    for rule in decision_path_rules(patient):
        print(f"  -> {rule}")

    G = build_hospital_graph()
    route = route_patient(G, "Triage Desk", dept, algorithm="A*")
    if route.found:
        steps = [f"{n} ({FLOOR_NAMES[G.nodes[n]['floor']]})" for n in route.path]
        print(f"\nRecommended A* Route (cost {route.cost:.1f}, {len(route.path) - 1} hops):")
        print("  " + " -> ".join(steps))


def routing_menu():
    print("\n--- 2. Hospital 3-Floor Graph Routing (BFS / UCS / A* / Greedy) ---")
    starts = ["Main Entrance", "Ambulance Bay", "Triage Desk"]
    for i, s in enumerate(starts, start=1):
        print(f"  {i}. {s}")
    start = starts[_ask_int("Start location", 3, 1, len(starts)) - 1]

    print()
    kinds = list(DEPARTMENT_KINDS.keys())
    for i, k in enumerate(kinds, start=1):
        print(f"  {i:2d}. {k:12s} ({DEPARTMENT_KINDS[k]})")
    kind = kinds[_ask_int("Target department", kinds.index("neurology") + 1, 1, len(kinds)) - 1]

    occ = _ask_float("Simulated hospital occupancy rate (0.0 to 0.8)", 0.0, 0.0, 0.8)
    G = build_hospital_graph(seed=SEED, occupancy_rate=occ)

    if kind == "neurology" and _ask_yes_no("Mark 'Neurology' unit full to test rerouting to 'Stroke Unit'?", True):
        G.nodes["Neurology"]["occupied"] = G.nodes["Neurology"]["capacity"]

    goals = goal_nodes(G, kind, only_available=True)
    if not goals:
        print(f"\nNo available '{kind}' units at occupancy={occ:.1f}.")
        return

    print(f"\nAvailable goals: {', '.join(goals)}")
    rows = []
    for name, fn in ALGORITHMS.items():
        r = fn(G, start, goals)
        rows.append({
            "Algorithm": name,
            "Destination": r.goal or "-",
            "Cost": round(r.cost, 2),
            "Hops": max(0, len(r.path) - 1),
            "Expanded": r.nodes_expanded,
            "Time (ms)": round(r.time_ms, 3),
            "Path": " -> ".join(r.path),
        })
    print("\n" + tabulate(rows, headers="keys", tablefmt="simple"))


def optimization_menu():
    print("\n--- 3. Patient -> Doctor/Room Scheduling Optimizer ---")
    n_wait = _ask_int("Waiting patients", 18, 5, 40)
    n_inc = _ask_int("Incoming patients", 12, 0, 30)
    seed = _ask_int("Scenario seed", SEED, 0, 9999)
    pop = _ask_int("GA population size", 60, 20, 200)
    gens = _ask_int("GA generations", 120, 20, 400)
    budget = pop * gens

    P = make_scenario(n_waiting=n_wait, n_incoming=n_inc, seed=seed)
    results = [
        ("FCFS", fcfs(P), 0.0),
        ("Priority Queue", priority_queue(P), 0.0),
    ]
    hc = hill_climbing(P, max_evals=budget, seed=seed)
    sa = simulated_annealing(P, max_evals=budget, seed=seed)
    ga = genetic_algorithm(P, pop_size=pop, generations=gens, seed_heuristic=True, seed=seed)
    results.extend([
        ("Hill Climbing", hc.schedule, hc.time_s),
        ("Simulated Annealing", sa.schedule, sa.time_s),
        ("Genetic Algorithm (seeded)", ga.schedule, ga.time_s),
    ])

    rows = []
    for name, sch, secs in results:
        s = P.summary(sch)
        rows.append({
            "Method": name,
            "Objective": round(s["objective"], 1),
            "Weighted Wait": round(s["weighted_mean_wait"], 2),
            "Wait Critical": round(s["mean_wait_Critical"], 2),
            "Wait High": round(s["mean_wait_High"], 2),
            "Crit Violations": s["critical_violations"],
            "Runtime (s)": round(secs, 2),
        })
    print("\n" + tabulate(rows, headers="keys", tablefmt="simple"))

    if _ask_yes_no("Print full GA schedule?", True):
        df = P.to_frame(ga.schedule).round(1)
        print("\n" + df.to_string(index=False))


def simulation_menu():
    print("\n--- 4. 24-Hour Discrete-Event ED Simulation & What-If Analysis ---")
    hours = _ask_int("Simulated hours", 24, 2, 24)
    load = _ask_float("Arrival load multiplier", 1.4, 0.5, 2.5)
    n_resus = _ask_int("Resuscitation rooms (try 2 vs 3)", 2, 1, 5)
    n_gen = _ask_int("General ER rooms", 3, 1, 8)
    n_doc = _ask_int("Doctors", 6, 4, 8)
    seed = _ask_int("Simulation seed", SEED, 0, 9999)

    base = EDSimulation(seed=seed, hours=hours, load_scale=load,
                        n_resus=n_resus, n_general=n_gen, n_doctors=n_doc)
    rows = []
    ga_sim = None
    for pol in ("FCFS", "Priority Queue", "GA re-optimization"):
        sim = EDSimulation(
            policy=pol, seed=seed, hours=hours,
            patients=base.clone_patients(),
            n_resus=n_resus, n_general=n_gen, n_doctors=n_doc,
        ).run()
        if pol == "GA re-optimization":
            ga_sim = sim
        k = sim.kpis()
        rows.append({
            "Policy": pol,
            "Patients": k["patients"],
            "Mean Wait": round(k["mean_wait"], 1),
            "Crit Wait": round(k["mean_wait_Critical"], 1),
            "High Wait": round(k["mean_wait_High"], 1),
            "Low Wait": round(k["mean_wait_Low"], 1),
            "Crit <=5m %": round(k["critical_within_5min_pct"], 1),
            "High <=10m %": round(k["high_within_10min_pct"], 1),
            "Doc Util %": round(k["doctor_utilization_pct"], 1),
            "Replans": k["replans"],
        })
    print("\n" + tabulate(rows, headers="keys", tablefmt="simple"))

    if ga_sim and ga_sim.events:
        print(f"\nGA Critical-Arrival Re-optimization Events ({len(ga_sim.events)} total, showing first 10):")
        for ev in ga_sim.events[:10]:
            print(" ", ev)


def show_results_summary():
    path = RESULTS_DIR / "RESULTS_SUMMARY.md"
    if path.exists():
        print("\n" + path.read_text(encoding="utf-8"))
    else:
        print("\nNo summary found yet. Run option 6 to generate all results.")


def main():
    print("=" * 64)
    print("  MediTriage CLI - Smart Emergency Department Decision System")
    print("=" * 64)
    while True:
        print("\nMain Menu:")
        print("  1. Patient Triage, Safety Override & XAI")
        print("  2. Hospital 3-Floor Graph Routing (BFS / UCS / A* / Greedy)")
        print("  3. Scheduling Optimizer (FCFS / PQ / HC / SA / GA)")
        print("  4. ED Discrete-Event Simulation & What-If Capacity")
        print("  5. View Saved Benchmark Summary")
        print("  6. Run Full Reproducible Pipeline (run_all.py)")
        print("  0. Exit")
        choice = _ask_int("Select option", 0, 0, 6)
        if choice == 0:
            print("Goodbye.")
            break
        if choice == 1:
            triage_menu()
        elif choice == 2:
            routing_menu()
        elif choice == 3:
            optimization_menu()
        elif choice == 4:
            simulation_menu()
        elif choice == 5:
            show_results_summary()
        elif choice == 6:
            from run_all import main as run_pipeline
            run_pipeline()


if __name__ == "__main__":
    main()
