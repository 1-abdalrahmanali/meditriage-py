# Team Task Split – 8 members

Each member **owns** one part: they must be able to run it, explain it, and answer examiner questions about it
(see `05_examiner_QA.md`). Everyone should also understand the overall architecture (slide 3) and the main results.

| # | Role | Owns (files) | Responsibilities | Presents slide(s) | Must master (Q&A) |
|---|---|---|---|---|---|
| 1 | **Team lead & architect** | `README.md`, `run_all.py`, `config.py` | Overall design, integration, reproducibility, final rehearsal, timekeeping | 1 Title, 2 Problem, 3 Architecture | Q1–Q4 (general) |
| 2 | **Data engineer** | `data/generate_dataset.py`, `data/DATASET.md` | Dataset generation, noise/missing values, class balance, data dictionary | 4 Data | Q5–Q9 |
| 3 | **ML engineer – models** | `learning/train.py` | Training DT/RF/LR/KNN, CV, grid search, metrics, confusion matrices | 5 Learning results | Q10–Q16 |
| 4 | **ML engineer – safety & explainability** | `learning/predict.py`, Registration page | Critical threshold, explanation, decision-tree rules, red flags | 6 Safety & explainability | Q14, Q17–Q19 |
| 5 | **Search engineer** | `search/` | Hospital graph, BFS/UCS/A*/Greedy, heuristic proof, comparison | 7 Searching | Q20–Q27 |
| 6 | **Optimization engineer** | `optimization/` | Problem model, decoder, GA/SA/HC, baselines, convergence & Gantt charts | 8–9 Optimization | Q28–Q37 |
| 7 | **Simulation engineer** | `simulation/` | Poisson arrivals, discrete-event simulation, re-planning, what-if analysis | 10 Simulation | Q38–Q43 |
| 8 | **UI / QA engineer** | `app/`, `tests/test_meditriage.py` | Streamlit dashboard, live demo, unit & UI tests, screenshots, demo script | 11 Live demo, 12 Testing | Q44–Q47 |

Slides 13 (Challenges) and 14 (Conclusion & future work) are shared. Each member presents the challenge from their own part.

## Timeline (suggested 3 weeks)
| Week | Milestone |
|---|---|
| 1 | Members 2–3: data + first model · 5: graph + BFS/UCS · 6: problem model + baselines · 8: app skeleton |
| 2 | 3–4: RF tuning, threshold, explanation · 5: A* + tests · 6: GA/SA/HC + charts · 7: simulation · 8: pages wired to modules |
| 3 | Everyone: run `run_all.py`, freeze results, write own slides, rehearse Q&A in pairs (ask each other the questions in `05_examiner_QA.md`) |

## Rules for the discussion day
* Member 8 runs the live demo (laptop prepared, `streamlit run app/Home.py` already started, browser at full screen).
* Backup: screenshots in `docs/screenshots/` and charts in `results/figures/` in case the laptop fails.
* Every member must be able to answer: *"What is the input and output of your part, and how does it connect to the others?"*
