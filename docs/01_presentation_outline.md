# Presentation outline – 14 slides (~12 minutes + live demo)

The finished deck is `presentation/MediTriage_Presentation.pptx`. Speaker notes are included in the file.

| # | Slide | Content | Visual | Speaker | Time |
|---|---|---|---|---|---|
| 1 | **Title** | MediTriage – Smart Patient Prioritization System · course, team | – | M1 | 0:20 |
| 2 | **The problem** | Crowded EDs; FCFS lets critical patients wait; manual triage is subjective; 3 questions: *who first? where? which doctor?* | 3 key facts | M1 | 0:50 |
| 3 | **Our solution & architecture** | Pipeline: Registration → Learning → Searching → Optimization → Dashboard, with Simulation driving it | architecture diagram | M1 | 1:00 |
| 4 | **Data** | 8,000 patients, 21 features, ESI/Manchester logic, noise + missing + hidden comorbidity, 5.5% critical | class distribution | M2 | 0:50 |
| 5 | **Learning: model comparison** | DT vs RF vs LR vs KNN; RF best (0.80 acc / 0.80 F1) | `model_comparison.png` | M3 | 1:00 |
| 6 | **Learning: safety & explainability** | Critical override t = 0.18 → critical recall 0.79 → 0.977; confusion matrix; feature importance; per-patient explanation | `cm_rf_override.png`, `feature_importance.png` | M4 | 1:00 |
| 7 | **Searching** | Hospital graph (39 nodes, 3 floors); BFS/UCS/A*/Greedy; admissible heuristic; A* optimal with −45% expansions | `search_showcase.png` + table | M5 | 1:10 |
| 8 | **Worked example: the problem** | 12-node ground-floor graph from the real map, whole-metre costs, h values; start T2, goal R2 (R1, R3 full) | graph drawing | M5 | 0:40 |
| 9 | **Worked example: A\* step by step** | Table of g, h, f and frontier for 5 steps; tie-break; stop when the goal is expanded; answer T2→T1→EH→R2 = 45 | trace table | M5 | 0:50 |
| 10 | **Worked example: four algorithms** | BFS 65 (10 nodes), UCS 45 (11), Greedy 48 (4), A\* 45 (5) on the same graph | 4 mini graphs | M5 | 0:40 |
| 11 | **Optimization: the model** | Chromosome, decoder, objective with penalties, GA operators | formula + operator list | M6 | 0:50 |
| 12 | **Optimization: results** | Convergence; −22.5% vs priority queue; High wait 44 → 26 min; Gantt before/after | `optimization_convergence.png`, `optimization_gantt.png` | M6 | 1:00 |
| 13 | **Simulation** | Poisson arrivals, event-driven re-planning on every arrival / critical arrival; −17% mean wait vs PQ; trade-off 79% vs 74% critical ≤5 min → hybrid; resus what-if 79% → 85% | `simulation_wait_by_priority.png` | M7 | 1:00 |
| 14 | **Live demo** | Register "Septic shock" → Critical + explanation → A* route → Live Queue → Optimize → Simulation page | app screenshots (backup) | M8 | 2:30 |
| 15 | **Engineering quality** | Modular code, 49 tests (incl. every UI page in English and Arabic), fixed seeds, `run_all.py`; bug caught by tests | test summary | M8 | 0:30 |
| 16 | **Challenges & solutions** | Imbalance, missing critical patients, heuristic rounding bug, GA feasibility, resus blocking, real-time re-planning | table | All | 0:50 |
| 17 | **Conclusion & future work** | 4 key numbers + "no single algorithm wins everything" + future work | – | M1 | 0:40 |

## Demo script (Member 8, ~2.5 min)
1. **Home**: "8 patients waiting, 3 High-priority alerts, live map."
2. **Patient Registration** → Quick-fill **Septic shock** → *Predict*. Show the red **Critical** badge, the probabilities and the "Why?" chart (low BP, high HR) → *Add to queue* → the A* route appears on the map.
3. **Hospital Routing** → target *Neurology*, open occupancy, set *Neurology* to 2/2 → the route changes to the *Stroke Unit*; compare the BFS/UCS/A* table.
4. **Live Queue** → *Optimize assignments (GA)* → comparison table + Gantt → *Start treatments due now*.
5. **ED Simulation** → *Run simulation* (12 h) → compare policies; set *Resus rooms = 3* and re-run to show the what-if.

**Backup plan:** if anything fails, open `docs/screenshots/` and `results/figures/`.
