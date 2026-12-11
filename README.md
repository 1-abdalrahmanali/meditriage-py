# 🏥 MediTriage – Smart Patient Prioritization System

**Course:** Artificial Intelligence (CSC 2105) · Level 2 · Egyptian Chinese University

MediTriage is an AI system for a hospital emergency department (ED). It:

1. **Learns** to classify each patient's priority (Low / Medium / High / Critical) from vitals and symptoms,
   with a confidence score and an explanation.
2. **Searches** the hospital graph (BFS, UCS, A*, Greedy) to route the patient to the nearest *available* department.
3. **Optimizes** the assignment of waiting patients to doctors and rooms (Genetic Algorithm, Simulated Annealing,
   Hill Climbing) against First-Come-First-Served and a `heapq` priority queue.
4. **Simulates** a full ED day with Poisson arrivals and re-optimizes the queue every time a patient arrives,
   immediately when a critical patient arrives.

Everything is shown in a multi-page **Streamlit** dashboard.

![Dashboard](docs/screenshots/app_dashboard.png)

---

## 1. Installation

Requires **Python 3.11+** (tested on 3.11 and 3.13).

```bash
cd MediTriage
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## 2. How to run

| What | Command | Time |
|---|---|---|
| **Launch the app** (single command) | `streamlit run app/Home.py` | opens http://localhost:8501 |
| Reproduce **all** results (data → models → experiments → charts → summary) | `python run_all.py` | ~4 min |
| Run the unit tests (49 tests) | `python -m pytest` | ~20 s |
| Hand-solvable search example (the 3 worked-example slides) | `python -m search.worked_example` | 1 s |
| Individual steps | `python -m data.generate_dataset` · `python -m learning.train` · `python -m search.compare` · `python -m optimization.compare` · `python -m simulation.run` | |

The trained model (`learning/models/triage_model.pkl`) and all results are already included, so the app
works right away. If the model file is missing or was saved by a different scikit-learn version, it is retrained automatically (~1 min, same seed).

**Language / اللغة:** the app speaks English and Arabic. Pick **العربية** at the top of the sidebar; the choice stays
on every page and survives a refresh (it is kept in the URL as `?lang=ar`). Translations live in `app/ar_strings.py`
and `app/i18n.py`; `tests/test_i18n.py` checks that every string is translated and every page works in Arabic.
The presentation (`MediTriage_Presentation.pptx`, delivered as a separate file) has bilingual speaker notes: English script + an Egyptian-Arabic version.

**Demo tips:** on *Patient Registration* use the "Quick-fill example" box (e.g. *Septic shock*, *Stroke symptoms*).
Use the **+10 min / +30 min** buttons in the sidebar to fast-forward the ED clock.

## 3. Project structure

```
MediTriage/
├── app/                         Streamlit UI
│   ├── Home.py                  live dashboard (entry point)
│   ├── ui_common.py             shared state / helpers
│   ├── i18n.py, ar_strings.py   English / Arabic interface
│   └── pages/                   1 Registration · 2 Live Queue · 3 Routing · 4 Optimizer · 5 Simulation · 6 Results
├── common/                      config (paths, seeds, priorities) + clinical helpers
├── data/                        generate_dataset.py, triage_dataset.csv, DATASET.md
├── learning/                    train.py (DT/RF/LR/KNN), predict.py (inference + explanation), models/*.pkl
├── search/                      hospital_graph.py, algorithms.py (BFS/UCS/A*/Greedy), visualize.py, compare.py
├── optimization/                problem.py (model + decoder), algorithms.py (GA/HC/SA), baselines.py, compare.py
├── simulation/                  ed_simulation.py (discrete-event, Poisson), run.py
├── tests/                       pytest suite (search, optimization, learning, simulation, every app page)
├── results/                     figures/*.png, tables/*.csv, RESULTS_SUMMARY.md
├── docs/                        presentation outline, results, challenges, team split, Q&A, Arabic explanation, screenshots
├── run_all.py                   reproduces every number
└── requirements.txt
```

## 4. The AI components

### 4.1 Learning – priority classification (`learning/`)
* **Data:** 8,000 synthetic patients generated from ESI/Manchester triage logic, with measurement noise,
  5% label noise, a hidden comorbidity factor and missing values ([data/DATASET.md](data/DATASET.md)).
  Public triage datasets (e.g. KTAS on Kaggle) need an account and accepting licence terms, so we built a documented generator instead; the code also accepts a real CSV with the same columns.
* **Pipeline:** median imputation → (scaling) → model. Stratified 80/20 split, 5-fold CV, grid search for the Random Forest.
* **Models:** Decision Tree, **Random Forest** (production), Logistic Regression, KNN.
* **Safety override:** if `P(Critical) ≥ t`, predict Critical. `t = 0.18` is tuned on out-of-fold training predictions
  (it maximizes critical recall while keeping critical precision ≥ 0.6).
* **Explainability:** "what-if-normal" counterfactual per feature + the Decision Tree's IF-THEN path.

| Model (test set, 1,600 patients) | Accuracy | Macro F1 | Critical recall | Under-triage |
|---|---|---|---|---|
| Decision Tree | 0.703 | 0.717 | 0.851 | 19.7% |
| Random Forest | **0.798** | **0.802** | 0.793 | 12.3% |
| Logistic Regression | 0.707 | 0.699 | 0.862 | 15.5% |
| KNN (k=15) | 0.705 | 0.687 | 0.448 | 22.4% |
| **RF + critical override (t=0.18)** | 0.785 | 0.777 | **0.977** | **11.3%** |

### 4.2 Searching – in-hospital routing (`search/`)
* The hospital is a weighted graph with 39 nodes on 3 floors and 2 elevator shafts. Corridor cost = length × congestion (≥ 1);
  elevator cost = 25 per floor. Departments have capacity and occupancy.
* Goal = **any available** department of the needed type (multi-goal search). BFS, UCS, A* and Greedy are written from scratch;
  networkx is only used as the graph container.
* **Heuristic:** `h(n) = min over goals [ straight-line distance + 25 × |floor difference| ]` → admissible and consistent (verified by unit tests).

| 359 random queries | Mean cost | Nodes expanded | Optimal |
|---|---|---|---|
| BFS | 103.2 | 20.8 | 65.7% |
| UCS | **100.3** | 20.2 | 100% |
| **A\*** | **100.3** | **11.1 (−45%)** | **100%** |
| Greedy | 111.0 | 8.0 | 70.8% |

### 4.3 Optimization – patient → doctor/room scheduling (`optimization/`)
* **Encoding:** permutation of the patients + one eligible doctor per patient. A **decoder** builds a feasible schedule
  (specialties, one patient per doctor/room, resus room for critical patients, one resus room always reserved).
* **Objective:** `Σ w·wait + 1000·Σ_crit max(0, wait−5) + 20·Σ_high max(0, wait−10)`, w = 10/5/2/1.
* **GA:** tournament selection (k=3), order crossover (OX) + uniform crossover on doctors, swap/insert/re-assign mutation, elitism 2.
  **SA:** geometric cooling, auto-calibrated T₀. **HC:** first-improvement with random restarts. Same budget (20,000 evaluations).

| Mean of 6 crowded-shift scenarios | Objective | Weighted mean wait (min) | vs PQ |
|---|---|---|---|
| FCFS | 187,425 | 73.6 | −640% |
| Priority Queue (heapq) | 25,321 | 67.1 | 0% |
| Hill Climbing | 19,940 | 49.0 | +21.3% |
| **Simulated Annealing** | **19,347** | **48.1** | **+23.6%** |
| **Genetic Algorithm** | 19,624 | 49.0 | +22.5% |

### 4.4 Probability / simulation (`simulation/`)
* **Non-homogeneous Poisson arrivals** (morning and evening peaks, thinning algorithm) of about 277 patients per day. Each patient is a dataset row
  triaged by the ML model. Log-normal service times. Discrete-event simulation with an event heap.
* **GA re-optimization** re-plans the waiting room on every arrival (about 195 re-plans per day, about 0.1 s each) and immediately on every critical arrival.
  A safety guard always dispatches critical patients first.

| Mean of 6 simulated days | Mean wait | Low wait | High wait | Critical wait | Critical ≤ 5 min |
|---|---|---|---|---|---|
| FCFS | 39.9 | 40.2 | 43.1 | 5.3 | 74% |
| Priority Queue | 58.9 | 142.2 | **11.4** | **4.5** | **79%** |
| **GA re-optimization** | **48.7 (−17%)** | **93.8 (−34%)** | 13.4 | 4.6 | 74% |

FCFS has the lowest *unweighted* mean only because it ignores urgency (High patients wait 43 min). The priority queue keeps slightly more critical patients
within 5 min (79% vs 74%), so we recommend a **hybrid**: Critical by strict priority, everyone else by the GA.

**What-if:** adding a 3rd resus room raises critical ≤ 5 min to **85%** and cuts the mean wait to **19 min**
(`results/tables/simulation_whatif_capacity.csv`).

Full discussion: [docs/02_results_and_conclusion.md](docs/02_results_and_conclusion.md).

## 5. Documentation
| File | Content |
|---|---|
| `docs/01_presentation_outline.md` | 14-slide outline with speaker notes |
| `docs/02_results_and_conclusion.md` | Results & conclusion (tables + charts) |
| `docs/03_challenges_and_solutions.md` | Challenges we met and how we solved them |
| `docs/04_team_task_split.md` | Task split for 8 members |
| `docs/05_examiner_QA.md` | Likely examiner questions with model answers |
| `docs/06_explanation_egyptian_arabic.md` | Full explanation of the project in Egyptian Arabic |
| `MediTriage_Presentation.pptx` (separate file) | The presentation (real charts and results); built by `build_deck.js`, kept outside this folder |

## 6. Reproducibility
All random seeds are fixed (`common/config.py → SEED = 42`). `python run_all.py` regenerates every CSV and PNG in
`results/` and `results/RESULTS_SUMMARY.md`.

> ⚠️ Educational project – not a medical device. Triage rules are simplified from ESI / Manchester principles.
