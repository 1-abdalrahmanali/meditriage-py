# Challenges & Proposed Solutions

Real problems we met while building MediTriage, how we solved them, and what we would do next.

| # | Challenge | What happened | Our solution | Evidence |
|---|---|---|---|---|
| 1 | **No downloadable public dataset** | Kaggle requires an account and licence terms, and the KTAS file is small (~1,200 rows) with only ~5% critical cases. | Built a *clinically grounded* generator (archetypes → hidden acuity → physiology → ESI/Manchester rules) and documented every step in `data/DATASET.md`. | `data/generate_dataset.py` |
| 2 | **Unrealistic 100% accuracy risk** | Labels computed by rules from the same features are trivially learnable. | Added measurement noise, 5% inter-rater label noise, a hidden comorbidity factor and missing values. Accuracy is now a realistic ~80%. | CV macro-F1 0.82 |
| 3 | **Imbalanced classes** | Critical is only 5.5% of patients, so a naive model ignores it. | Stratified split, `class_weight="balanced"`, macro metrics and a **critical-recall** metric instead of accuracy only. | Table 1 |
| 4 | **Missing critical patients** | The best RF found only 79% of critical cases. | A **safety-override threshold** on P(Critical), tuned on out-of-fold data (not the test set). Critical recall rose to **97.7%**. | `critical_threshold.png` |
| 5 | **Unstable threshold tuning** | A 600-row validation split had only ~28 critical cases, so the chosen threshold was noisy (0.12). | Switched to 5-fold **out-of-fold** probabilities on the whole training set (~350 critical cases). | `learning/train.py` |
| 6 | **Missing values** | 2–6% of vitals are missing (busy ED). | `SimpleImputer(strategy="median")` inside the sklearn **Pipeline**, so imputation is learned only from training folds (no leakage). | `learning/train.py` |
| 7 | **Black-box predictions** | Doctors will not trust a model they don't understand. | "What-if-normal" counterfactual explanation + the Decision Tree's IF-THEN path + red-flag list in the UI. | Registration page |
| 8 | **Admissible heuristic across floors** | Euclidean distance ignores elevators; rounding edge weights made one edge 0.002 cheaper than its straight line, so h was *not* admissible. **A unit test caught it.** | h = 2-D distance + 25 × floor difference; edge weights rounded **up**. Tests verify admissibility and consistency on every node/edge. | `tests/test_search.py` |
| 9 | **"Nearest *available*" department** | Classic search has one goal; departments can be full. | Multi-goal search: the goal set = departments of the right type with free capacity, and h = min over goals. | Routing page |
| 10 | **Infeasible schedules in the GA** | Random chromosomes could give a neurologist's patient to a general doctor or double-book a room. | Encoding = permutation + doctor chosen only from the **eligible list**. A **decoder** builds the schedule, so every individual is feasible by construction (no repair, no penalty needed). | `optimization/problem.py` |
| 11 | **GA premature convergence / slow convergence** | Early runs plateaued above the priority-queue baseline. | Tournament selection (k=3), order crossover (OX) that preserves relative order, 3 mutation operators, elitism 2, optional seeding with the PQ solution. All methods get the same evaluation budget for a fair comparison. | `optimization_convergence.png` |
| 12 | **Penalty scaling** | With a small critical penalty the optimizer delayed critical patients to save total minutes. | Penalty of 1000 per minute beyond 5 min for critical, 20 per minute beyond 10 min for high, which makes them practically hard constraints. | objective in `problem.py` |
| 13 | **Unrealistic scenario** | First scenario had critical patients "already waiting for 90 min" and was so overloaded that no method could help. | Backlog age depends on priority (critical ≤ 2 min, high ≤ 10 min…) and the load was tuned to a busy but feasible shift. | `make_scenario()` |
| 14 | **Resus rooms blocked by non-critical patients** | Simulation showed critical patients waiting because both resus rooms were occupied by stable patients. | **Resus reservation rule**: one resus room is always kept free for critical patients (in both the optimizer and the simulation). | simulation diagnosis |
| 15 | **Real-time re-planning** | The plan must change when a critical patient arrives. A stale plan made new High patients queue behind old Low ones. | Event-driven re-planning on every arrival (small, fast GA seeded with the PQ solution, about 0.1 s) and immediately on critical arrivals, plus a **critical-first safety guard**. | `simulation/ed_simulation.py` |
| 16 | **Noisy simulation statistics** | With ~12 critical patients/day, "% within 5 min" changes by ±3% from one patient. | Averaged over 6 days, same patients replayed for every policy (common random numbers), reported means **and** tail percentiles. | `simulation_runs.csv` |
| 17 | **Streamlit quirks** | A one-line `if/else` expression broke Streamlit "magic"; `A*` was rendered as italic Markdown. | Plain `if` blocks, escaped Markdown, and **automated tests for every page** using `streamlit.testing.AppTest`. | `tests/test_app.py` |

## Proposed future work
1. **Real data:** retrain on the public KTAS (Korean triage) or MIMIC-IV-ED datasets, and validate with ED physicians.
2. **Better models:** gradient boosting (XGBoost/LightGBM), probability calibration, SHAP explanations.
3. **Fairness check:** compare under-triage rates across age and gender groups.
4. **Optimization:** multi-objective GA (NSGA-II) for waiting time vs. doctor workload, and a hybrid GA + local search (memetic algorithm).
5. **Search:** dynamic edge weights (crowded corridors, broken elevator), D\* Lite for re-routing while moving.
6. **Simulation:** model lab/radiology queues and doctor shifts, then use the simulator to tune staffing (simulation-based optimization).
7. **Deployment:** connect to the hospital information system through FHIR, plus an Arabic UI for nurses.
