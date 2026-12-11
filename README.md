# 🏥 MediTriage – Smart Patient Prioritization System

**Course:** Artificial Intelligence (CSC 2105) · Level 2 · Egyptian Chinese University  
**Tech Stack:** Python 3.11+ · scikit-learn · NetworkX · NumPy / Pandas · Matplotlib · pytest (Console CLI, no GUI)

MediTriage is a complete, end-to-end **Emergency Department (ED) Decision-Support System** that answers the three critical questions every crowded emergency room faces in real time:

1. **Who gets treated first?** → **Learning** classifies each arriving patient (`Low`, `Medium`, `High`, `Critical`) from vitals and symptoms, applies a tuned clinical safety override, and explains *why*.
2. **Where should the patient go?** → **Searching** navigates a 3-floor, 39-node hospital graph using **BFS, UCS, A\*, and Greedy** to route the patient to the nearest *available* department.
3. **Which doctor & room treat each patient, and when?** → **Optimization** uses **Genetic Algorithm (GA), Simulated Annealing (SA), and Hill Climbing (HC)** to schedule waiting patients across doctors and rooms, minimizing weighted wait times and critical delays.
4. **How does it hold up over a full 24-hour shift?** → **Bonus Simulation** models Poisson arrivals, random service times, and dynamic GA re-optimization across a full simulated ED day.

---

## Table of Contents
1. [System Pipeline (How Everything Connects)](#-system-pipeline-how-everything-connects)
2. [Where Each AI Requirement Is Located](#-where-each-ai-requirement-is-located)
3. [Bonus Features (Technical Complexity & Creativity)](#-bonus-features-technical-complexity--creativity)
4. [Clean Project Structure](#-clean-project-structure)
5. [File-by-File Guide (Every File Explained)](#-file-by-file-guide-every-file-explained)
6. [How Each Component Works & Benchmark Results](#-how-each-component-works--benchmark-results)
7. [Quick Start & Commands](#-quick-start--commands)
8. [2-Minute Live Demo Walkthrough](#-2-minute-live-demo-walkthrough)

---

## 🔄 System Pipeline (How Everything Connects)

```text
  Patient Arrives (Form or Poisson Stream)
        │
        ▼
  [1. LEARNING]  learning/predict.py  (trained in learning/train.py)
        │  • Imputes missing vitals -> Random Forest classifies Low/Medium/High/Critical
        │  • Safety Override forces Critical if P(Critical) >= 0.18
        │  • Outputs priority, confidence, counterfactual "Why?" chart & red flags
        ▼
  [2. SEARCHING]  search/algorithms.py  (on map in search/hospital_graph.py)
        │  • Maps priority + required specialty -> target department (e.g., Resus, Neurology)
        │  • Multi-goal A* routes from Entrance/Triage to nearest AVAILABLE unit
        ▼
  [3. OPTIMIZATION]  optimization/algorithms.py + optimization/problem.py
        │  • Schedules all waiting patients onto eligible doctors & compatible rooms
        │  • GA / SA / HC minimize weighted wait + heavy Critical (>5 min) penalties
        ▼
  [4. SIMULATION & CONSOLE CLI]  simulation/ed_simulation.py  +  cli.py
           • Replays 24h Poisson arrivals with dynamic GA re-planning
           • Interactive console-only menu for triage, routing, scheduling & simulation
```

---

## 📍 Where Each AI Requirement Is Located

Every mandatory requirement of the course rubric lives in its own dedicated, self-explanatory module:

| Requirement | Folder / Files | Key Functions / Classes | Console CLI |
| :--- | :--- | :--- | :--- |
| **1. Learning** *(Supervised ML + Tuning)* | `data/generate_dataset.py`<br>`learning/train.py`<br>`learning/predict.py` | `generate()`, `triage_rule()`<br>`build_models()`, `tune_threshold()`<br>`predict()`, `explain()`, `decision_path_rules()` | `cli.py` (Option 1) |
| **2. Searching** *(Uninformed & Informed)* | `search/hospital_graph.py`<br>`search/algorithms.py`<br>`search/compare.py` | `build_hospital_graph()`, `goal_nodes()`<br>`bfs()`, `ucs()`, `astar()`, `greedy()`, `make_heuristic()`<br>`run_experiment()`, `draw_search()` | `cli.py` (Option 2) |
| **3. Optimization** *(Meta-heuristics & CSP)* | `optimization/problem.py`<br>`optimization/algorithms.py`<br>`optimization/compare.py` | `SchedulingProblem`, `decode()`, `objective()`<br>`genetic_algorithm()`, `simulated_annealing()`, `hill_climbing()`, `fcfs()`, `priority_queue()` | `cli.py` (Option 3) |
| **Shared Config & Rules** | `config.py` | `FEATURES`, `PRIORITIES`, `PRIORITY_WEIGHTS`, `required_specialty()`, `red_flags()` | Used by all modules |

---

## ⭐ Bonus Features (Technical Complexity & Creativity)

Beyond the three core AI pillars, MediTriage includes five console-ready engineering and AI bonus extensions:

1. **24-Hour Discrete-Event ED Simulation & Probability Modeling**  
   *Located in:* `simulation/ed_simulation.py`, `simulation/run.py`, `cli.py`  
   Simulates ~277 patients/day arriving via a **non-homogeneous Poisson process** (Lewis–Shedler thinning with morning and evening peaks) and **log-normal** service times. The **GA re-optimization** policy dynamically re-plans the waiting queue on arrivals and *immediately* whenever a `Critical` patient arrives, plus supports **"What-if" capacity experiments** (e.g., adding a 3rd resuscitation room).
2. **Clinical Safety-Override Layer (Out-of-Fold Threshold Tuning)**  
   *Located in:* `learning/train.py` (`tune_threshold`) & `learning/predict.py` (`apply_critical_override`)  
   Because missing a `Critical` patient (under-triage) is life-threatening, we tune a probability threshold (`t = 0.18`) on 5-fold out-of-fold training predictions: if `P(Critical) >= 0.18`, the patient is escalated to `Critical`, boosting **Critical recall from 79.3% to 97.7%**.
3. **Explainable AI (XAI) & Automated Clinical Red Flags**  
   *Located in:* `learning/predict.py` (`explain`, `decision_path_rules`), `config.py` (`red_flags`), `cli.py`  
   Every triage prediction prints a *"What-if-normal"* counterfactual table showing which abnormal vitals/symptoms drove the decision, the Decision Tree's `IF-THEN` rule trace, and vital-sign danger alerts (hypoxia, hypotension, severe tachycardia, low AVPU).
4. **Multi-Goal, Capacity-Aware 3-Floor Graph Routing**  
   *Located in:* `search/hospital_graph.py` & `search/algorithms.py`  
   All four search algorithms (`BFS`, `UCS`, `A*`, `Greedy`) are implemented **from scratch** (NetworkX is used strictly as a graph container). Routing automatically skips full units (e.g., if `Neurology` is at full capacity, A\* reroutes to `Stroke Unit`) using a proven **admissible and consistent** multi-floor heuristic.
5. **Automated Unit Test Suite & One-Command Reproducibility**  
   *Located in:* `tests/test_meditriage.py`, `run_all.py`  
   Fixed global seed (`SEED = 42` in `config.py`) lets `python run_all.py` regenerate all datasets, models, tables, and charts identically. `pytest` verifies algorithm correctness, heuristic admissibility/consistency, schedule feasibility, simulation invariants, and console CLI flows.

---

## 📁 Clean Project Structure

The codebase is organized into **15 self-explanatory Python files** (plus documentation, datasets, and generated benchmarks):

```text
meditriage-py/
├── cli.py                                 # Console-based interactive terminal menu (no GUI)
├── config.py                              # Shared paths, seed, priorities, features, clinical rules
├── run_all.py                             # Reproduces dataset -> learning -> search -> optimization -> simulation -> summary
├── requirements.txt                       # Python package dependencies
├── pytest.ini                             # Pytest configuration (sets pythonpath and test directory)
├── .gitignore                             # Ignores __pycache__, *.pyc, .pytest_cache, .venv
├── README.md                              # Project overview and complete file-by-file guide
│
├── data/
│   ├── generate_dataset.py                # Clinically grounded 8,000-patient synthetic data generator
│   ├── triage_dataset.csv                 # Generated dataset (8,000 patients x 25 columns)
│   └── DATASET.md                         # Data dictionary and 6-step generation documentation
│
├── learning/                              # [PILLAR 1: LEARNING]
│   ├── train.py                           # Trains DT, RF, LR, KNN; GridSearchCV; tunes critical threshold; saves plots
│   ├── predict.py                         # Loads model, predicts with safety override, generates counterfactual explanations
│   └── models/triage_model.pkl            # Saved Random Forest + Decision Tree bundle & medians
│
├── search/                                # [PILLAR 2: SEARCHING]
│   ├── hospital_graph.py                  # 39-node, 3-floor hospital graph with capacities, congestion, and elevators
│   ├── algorithms.py                      # Hand-written BFS, UCS, A*, Greedy + admissible multi-goal heuristic
│   └── compare.py                         # 359-query benchmark + Matplotlib search comparison & showcase plots
│
├── optimization/                          # [PILLAR 3: OPTIMIZATION]
│   ├── problem.py                         # SchedulingProblem encoding, feasible schedule decoder, penalty objective
│   ├── algorithms.py                      # FCFS & heapq Priority Queue baselines + GA, Hill Climbing, Simulated Annealing
│   └── compare.py                         # 6-scenario benchmark + convergence, Gantt, and wait-time charts
│
├── simulation/                            # [BONUS: PROBABILITY & DISCRETE-EVENT SIMULATION]
│   ├── ed_simulation.py                   # 24-hour ED simulator with Poisson arrivals & event-driven GA re-planning
│   └── run.py                             # Runs 6 simulated days across policies and plots queue/arrival/wait charts
│
├── tests/
│   └── test_meditriage.py                 # Unified test suite covering Data, Learning, Search, Optimization, Simulation & CLI
│
├── results/
│   ├── RESULTS_SUMMARY.md                 # Auto-generated Markdown report of all headline benchmark tables
│   ├── tables/                            # Generated CSV/JSON/TXT benchmark outputs & classification reports
│   └── figures/                           # Generated PNG plots for presentation & report
│
└── docs/
    ├── 01_presentation_outline.md         # Slide-by-slide presentation guide & 2.5-minute demo script
    ├── 02_results_and_conclusion.md       # Detailed experimental analysis and interpretation
    ├── 03_challenges_and_solutions.md     # 17 real engineering/AI challenges solved + future work
    ├── 04_team_task_split.md              # Clear 8-member ownership map for individual Q&A
    ├── 05_examiner_QA.md                  # 47 likely examiner questions with model answers
    └── 06_explanation_egyptian_arabic.md  # Full walkthrough of the project in Egyptian Arabic
```

---

## 📖 File-by-File Guide (Every File Explained)

### Root & Configuration
| File | Purpose & What It Contains |
| :--- | :--- |
| `cli.py` | **Console-only interactive terminal program.** Runs entirely in the command prompt with a numbered menu covering triage/XAI/red flags, 3-floor routing, scheduling optimization, 24h ED simulation & what-if capacity, and benchmark summaries. |
| `config.py` | **Single source of truth for the entire repo.** Defines paths (`DATASET_PATH`, `MODEL_PATH`, `FIG_DIR`, `TABLE_DIR`), `SEED = 42`, priority levels (`Low`, `Medium`, `High`, `Critical`), optimizer weights (`1, 2, 5, 10`), target max waits, the 21 model `FEATURES`, medical `SPECIALTIES`, `required_specialty()` rule mapper, and `red_flags()` vital-sign danger detector. |
| `run_all.py` | **Master reproducibility script.** Executes all 6 pipeline stages in order (`generate_dataset` → `learning.train` → `search.compare` → `optimization.compare` → `simulation.run` → `write_summary()`) and writes `results/RESULTS_SUMMARY.md`. |
| `requirements.txt` | Lists the 8 required Python packages (`numpy`, `pandas`, `scikit-learn`, `networkx`, `matplotlib`, `joblib`, `tabulate`, `pytest`). |
| `pytest.ini` | Configures `pytest` with `pythonpath = .`, `testpaths = tests`, and clean warning filters. |
| `.gitignore` | Keeps local cache/venv folders (`__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `.venv/`, `venv/`) out of Git commits. |

### `data/` — Dataset Generation
| File | Purpose & What It Contains |
| :--- | :--- |
| `data/generate_dataset.py` | **Clinically grounded synthetic ED generator.** Samples 8,000 patients across 7 clinical archetypes (`minor`, `abdominal`, `infection`, `respiratory`, `cardiac`, `trauma`, `neuro`), draws a hidden acuity score, generates physiology, applies ESI/Manchester `triage_rule()`, adds a hidden comorbidity, and injects realistic vital measurement noise, 5% adjacent nurse-disagreement label noise, and 2–6% missing values (MCAR). |
| `data/triage_dataset.csv` | **The saved 8,000-patient dataset** generated by `generate_dataset.py` (5.5% Critical, 31.0% High, 37.7% Medium, 25.8% Low). |
| `data/DATASET.md` | Documents the 6-step generation logic, class counts, missingness stats, and the 21 feature columns. |

### `learning/` — Supervised Machine Learning
| File | Purpose & What It Contains |
| :--- | :--- |
| `learning/train.py` | **Model training, tuning & evaluation.** Splits `triage_dataset.csv` 80/20 stratified, builds `scikit-learn` pipelines (`SimpleImputer(median)` + optional `StandardScaler` + classifier), runs 5-fold CV and `GridSearchCV` for Random Forest, compares **Decision Tree, Random Forest, Logistic Regression, and KNN**, tunes the `critical_threshold` (`t = 0.18`) on 5-fold out-of-fold probabilities, saves `triage_model.pkl`, and exports confusion matrices, feature importance, and comparison figures. |
| `learning/predict.py` | **Inference, safety override & explainability.** `load_model()` loads (or auto-retrains if missing/incompatible) `triage_model.pkl`. `predict()` computes class probabilities and applies `apply_critical_override()`. `explain()` runs "what-if-normal" counterfactual perturbations to rank the top features driving the prediction. `decision_path_rules()` extracts human-readable `IF-THEN` rules from the Decision Tree. |
| `learning/models/triage_model.pkl` | Pre-trained compressed `joblib` bundle storing the tuned Random Forest pipeline, Decision Tree, `critical_threshold`, `feature_medians`, and test metrics. |

### `search/` — Uninformed & Informed Graph Search
| File | Purpose & What It Contains |
| :--- | :--- |
| `search/hospital_graph.py` | **39-node, 3-floor weighted hospital graph.** Models Ground Floor (entrances, triage, ER rooms, Resus Room, Trauma Bays, X-Ray, CT, Lab), First Floor (Cardiology, Cath Lab, Neurology, Stroke Unit, ORs), and Second Floor (ICU, Cardiac ICU, Wards) connected by 2 elevator shafts (`ELEVATOR_COST = 25.0`/floor). Edge weights multiply 2D distance by corridor congestion (`>= 1.0`) rounded up to preserve heuristic admissibility. Tracks `capacity` and `occupied` beds via `is_available()` and `goal_nodes()`. |
| `search/algorithms.py` | **All search algorithms written from scratch.** Implements `bfs()` (FIFO queue), `_best_first()` shared engine with closed set, `ucs()` (`f = g`), `astar()` (`f = g + h`), `greedy()` (`f = h`), and `make_heuristic()` (`2D distance + 25 * |floor_diff|` minimized across all available goals). Provides `route_patient()` for the app. |
| `search/compare.py` | **Search experiment & plotting.** Runs 400 random routing requests (yielding 359 valid non-trivial queries) across occupancy rates `0%`, `30%`, `60%` comparing all 4 algorithms on path cost, hops, nodes expanded, max frontier, and optimality. Contains `draw_search()` to generate `search_comparison.png` and `search_showcase.png`. |

### `optimization/` — Scheduling & Meta-Heuristics
| File | Purpose & What It Contains |
| :--- | :--- |
| `optimization/problem.py` | **Scheduling problem formulation & feasible decoder.** Defines `Patient`, `Doctor`, `Room`, `Schedule`, and `SchedulingProblem`. A candidate solution is `(order permutation, eligible doctor index per patient)`. `decode()` schedules each patient into the earliest free compatible room (reserving the last resus room exclusively for `Critical` patients) so **hard constraints are satisfied by construction**. `objective()` minimizes weighted wait (`10/5/2/1`) plus heavy penalties (`1000/min` over 5 min for `Critical`, `20/min` over 10 min for `High`). `make_scenario()` builds realistic 30-patient crowded ED snapshots from the dataset. |
| `optimization/algorithms.py` | **Baselines & meta-heuristic optimizers.** Implements non-AI baselines `fcfs()` and `priority_queue()` (`heapq` by `(-priority, arrival)`), shared neighborhood operators (`swap`, `insertion`, `doctor reassign`) and `order_crossover()`, plus **Genetic Algorithm (`genetic_algorithm`)**, **Hill Climbing with random restarts (`hill_climbing`)**, and **Simulated Annealing (`simulated_annealing`)**. |
| `optimization/compare.py` | **Optimization benchmark & plotting.** Evaluates FCFS, Priority Queue, HC, SA, GA, and seeded GA across 6 crowded ED scenarios under an identical `20,000`-evaluation budget, exporting `optimization_comparison.csv` and plots (`optimization_convergence.png`, `optimization_gantt.png`, `optimization_wait_by_priority.png`, `optimization_improvement_box.png`). |

### `simulation/` — Probability & Discrete-Event Simulation (Bonus)
| File | Purpose & What It Contains |
| :--- | :--- |
| `simulation/ed_simulation.py` | **24-hour discrete-event ED simulator.** Generates arrival timestamps via a **non-homogeneous Poisson process** (`arrival_rate()` + `poisson_arrivals()` thinning), samples real rows from `triage_dataset.csv`, runs ML `predict()`, samples log-normal treatment durations, and simulates an event heap (`arrival` / `finish`) under `FCFS`, `Priority Queue`, `GA re-optimization`, and `Priority Queue (oracle)`. Includes a critical-first safety guard and dynamic `_replan()` whenever patients arrive. |
| `simulation/run.py` | **Multi-day simulation runner & plotting.** Replays the exact same patients across 6 simulated 24-hour days (`DAY_SEEDS`) for every policy, saves `simulation_comparison.csv` and event logs, and draws arrival histograms, queue-size curves, wait-time bars, and doctor utilization charts. |

### `tests/`, `results/`, and `docs/`
| File / Folder | Purpose & What It Contains |
| :--- | :--- |
| `tests/test_meditriage.py` | **Unified automated test suite** verifying dataset reproducibility, ML critical recall (`>= 0.85`), counterfactual explainability, search graph connectivity, A\* optimality vs. NetworkX Dijkstra, heuristic admissibility & consistency, full-department rerouting, GA/SA/HC hard-constraint feasibility & monotonicity, Poisson arrival rate accuracy, simulation consistency, and console CLI flows. |
| `results/RESULTS_SUMMARY.md` | Auto-generated summary of all headline tables (`results/tables/*.csv`, `rf_classification_report.txt`, `learning_summary.json`) and plots (`results/figures/*.png`). |
| `docs/01_presentation_outline.md` | 17-slide presentation plan + speaker timings + live demo script. |
| `docs/02_results_and_conclusion.md` | Full scientific interpretation of every table and chart. |
| `docs/03_challenges_and_solutions.md` | 17 real technical/clinical challenges encountered and how each was solved + future work. |
| `docs/04_team_task_split.md` | Role and file ownership breakdown across 8 team members for individual evaluation Q&A. |
| `docs/05_examiner_QA.md` | 47 anticipated examiner questions with concise answers covering every module. |
| `docs/06_explanation_egyptian_arabic.md` | Complete explanation of the entire system in Egyptian Arabic for team preparation. |

---

## 📊 How Each Component Works & Benchmark Results

### 1. Learning (`learning/train.py`, `learning/predict.py`)
* **Dataset:** 8,000 patients (`data/triage_dataset.csv`), 21 features, 80/20 stratified split (6,400 train / 1,600 test), 5-fold cross-validation, `SimpleImputer(strategy="median")` inside the pipeline (no data leakage).
* **Safety Override:** Threshold `t = 0.18` tuned on 5-fold out-of-fold training probabilities to maximize `Critical` recall while keeping `Critical` precision `>= 0.60`.

| Model (test set, 1,600 patients) | Accuracy | Macro F1 | Critical Recall | Under-triage Rate |
| :--- | :---: | :---: | :---: | :---: |
| Decision Tree (`max_depth=7`) | 0.703 | 0.717 | 0.851 | 19.7% |
| **Random Forest (300 trees)** | **0.798** | **0.802** | 0.793 | 12.3% |
| Logistic Regression | 0.707 | 0.699 | 0.862 | 15.5% |
| KNN (`k=15`) | 0.705 | 0.687 | 0.448 | 22.4% |
| **RF + critical override (`t=0.18`)** | 0.785 | 0.777 | **0.977** | **11.3%** |

### 2. Searching (`search/hospital_graph.py`, `search/algorithms.py`)
* **Graph:** 39 nodes across 3 floors and 2 elevator shafts; corridor cost = `distance * congestion` (`>= 1.0`), elevator = `25` per floor.
* **Heuristic:** `h(n) = min_{g in available_goals} [ dist2d(n, g) + 25 * |floor(n) - floor(g)| ]` (admissible & consistent).

| 359 Random Queries | Mean Path Cost | Mean Nodes Expanded | Optimal Rate |
| :--- | :---: | :---: | :---: |
| BFS | 103.2 | 20.8 | 65.7% |
| UCS | **100.3** | 20.2 | **100%** |
| **A\*** | **100.3** | **11.1 (−45%)** | **100%** |
| Greedy Best-First | 111.0 | 8.0 | 70.8% |

### 3. Optimization (`optimization/problem.py`, `optimization/algorithms.py`)
* **Objective:** Minimize `sum(w_p * wait_p) + 1000 * sum_crit(max(0, wait - 5)) + 20 * sum_high(max(0, wait - 10))` with weights `10 / 5 / 2 / 1`, 6 specialty doctors, and 5 rooms (one resus room always reserved for `Critical` patients). Equal budget: `20,000` evaluations.

| Mean of 6 Crowded Scenarios | Objective | Weighted Mean Wait (min) | vs Priority Queue |
| :--- | :---: | :---: | :---: |
| FCFS | 187,425 | 73.6 | −640.2% |
| Priority Queue (`heapq`) | 25,321 | 67.1 | 0.0% |
| Hill Climbing (restarts) | 19,940 | 49.0 | +21.3% |
| **Simulated Annealing** | **19,347** | **48.1** | **+23.6%** |
| **Genetic Algorithm** | 19,624 | 49.0 | +22.5% |

### 4. Bonus ED Simulation (`simulation/ed_simulation.py`)
* **24-Hour Days (mean of 6 days, ~277 patients/day):** GA re-optimization cuts overall mean wait by **17%** (`58.9 -> 48.7 min`) and Low-priority wait by **34%** (`142.2 -> 93.8 min`) vs. Priority Queue while keeping Critical wait at `4.6 min`.
* **Capacity What-If:** Adding a 3rd Resus Room raises `Critical <= 5 min` from **74% to 85%** and cuts overall mean wait to **18.8 min**.

---

## 🚀 Quick Start & Commands

### Installation
Requires **Python 3.11+**:

```bash
git clone https://github.com/1-abdalrahmanali/meditriage-py.git
cd meditriage-py
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### Run Commands
| Task | Command | Notes |
| :--- | :--- | :--- |
| **Launch Interactive Console CLI** | `python cli.py` | Terminal-only menu (no GUI) |
| **Run All Unit & CLI Tests** | `python -m pytest -v` | Runs `tests/test_meditriage.py` |
| **Reproduce All Experiments & Charts** | `python run_all.py` | Regenerates dataset, models, CSVs & PNGs (~3–4 min) |
| **Run Individual Modules** | `python -m data.generate_dataset`<br>`python -m learning.train`<br>`python -m search.compare`<br>`python -m optimization.compare`<br>`python -m simulation.run` | Run any stage independently |

---

## 🎬 2-Minute Console Demo Walkthrough

1. **Launch CLI (`python cli.py`):** Open the terminal menu.
2. **Option 1 – Patient Triage & XAI:** Select preset **3 (Septic shock)** to print the **Critical** prediction, tuned safety override status, vital-sign red flags, *"What-if-normal"* counterfactual impacts, Decision Tree `IF-THEN` rules, and the A\* path from `Triage Desk`.
3. **Option 2 – Hospital Routing:** Select **Neurology** and mark `Neurology` full to show A\* automatically rerouting to `Stroke Unit` while expanding ~45% fewer nodes than UCS.
4. **Option 3 – Scheduling Optimizer:** Compare FCFS, Priority Queue, Hill Climbing, Simulated Annealing, and Genetic Algorithm on a crowded ED snapshot.
5. **Option 4 – ED Simulation:** Run a 24-hour Poisson day with `2` resus rooms vs. `3` resus rooms to demonstrate the what-if capacity improvement.

> ⚠️ **Educational Notice:** MediTriage is an academic AI course project (CSC 2105) and not a certified medical device. Triage logic is simplified from ESI / Manchester triage guidelines.
