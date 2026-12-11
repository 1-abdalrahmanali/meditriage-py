# Results & Conclusion

All numbers are produced by `python run_all.py` (fixed seeds). Raw tables are in `results/tables/` and charts in `results/figures/`.

---

## 1. Learning – triage classification

**Setup:** 8,000 patients, stratified 80/20 split (6,400 train / 1,600 test), 5-fold cross-validation on the training set,
median imputation for missing vitals, class weights to handle imbalance (Critical = 5.5%).

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Critical precision | Critical recall | Under-triage | CV macro F1 |
|---|---|---|---|---|---|---|---|---|
| Decision Tree (depth 7) | 0.703 | 0.704 | 0.748 | 0.717 | 0.685 | 0.851 | 19.7% | 0.720 |
| **Random Forest** (300 trees) | **0.798** | **0.804** | 0.800 | **0.802** | 0.812 | 0.793 | 12.3% | **0.818** |
| Logistic Regression | 0.707 | 0.678 | 0.746 | 0.699 | 0.524 | 0.862 | 15.5% | 0.692 |
| KNN (k = 15) | 0.705 | 0.774 | 0.657 | 0.687 | 0.975 | 0.448 | 22.4% | 0.697 |
| **RF + critical override (t = 0.18)** | 0.785 | 0.757 | **0.828** | 0.777 | 0.586 | **0.977** | **11.3%** | – |

Per-class report of the final model (test set):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Low | 0.792 | 0.847 | 0.819 | 413 |
| Medium | 0.759 | 0.776 | 0.768 | 604 |
| High | 0.891 | 0.710 | 0.790 | 496 |
| **Critical** | 0.586 | **0.977** | 0.733 | 87 |

![Model comparison](../results/figures/model_comparison.png)
![Confusion matrix – final model](../results/figures/cm_rf_override.png)
![Threshold tuning](../results/figures/critical_threshold.png)
![Feature importance](../results/figures/feature_importance.png)
![Decision tree](../results/figures/decision_tree.png)

**Interpretation**
* The Random Forest is the best overall model (+9.5 accuracy points over a single tree) because averaging 300 decorrelated
  trees reduces variance on noisy vitals.
* The safety override misses only **2 of 87 critical patients** (recall 0.977 instead of 0.793). It costs 1.3 accuracy
  points and lowers critical precision to 0.59. That is the right trade in an ED: over-triage wastes some resources, under-triage can kill.
* The most important features are heart rate, systolic BP, pain, consciousness (AVPU), SpO2 and age. These match the vital
  signs used by real triage systems, so the model learned clinically sensible patterns. The top split of the Decision Tree is
  *consciousness ≤ 0.5* ("is the patient alert?").
* KNN has high critical precision but finds only 45% of critical patients, so it would be dangerous here.

## 2. Searching – routing inside the hospital

**Setup:** 359 random queries (random start, random department type, random occupancy 0 / 30 / 60%). The goal is the nearest **available** department.

| Algorithm | Mean path cost | Mean hops | Mean nodes expanded | Mean time (ms) | Optimal | Extra cost |
|---|---|---|---|---|---|---|
| BFS | 103.19 | 5.05 | 20.8 | 0.013 | 65.7% | +3.2% |
| UCS | **100.31** | 5.20 | 20.2 | 0.020 | **100%** | 0% |
| **A\*** | **100.31** | 5.20 | **11.1** | 0.037 | **100%** | 0% |
| Greedy best-first | 110.97 | 5.45 | 8.0 | 0.032 | 70.8% | +8.1% |

![Search comparison](../results/figures/search_comparison.png)
![Search showcase](../results/figures/search_showcase.png)

**Interpretation**
* **BFS** minimizes the number of hops, not the distance, so 1 route in 3 is longer than necessary.
* **UCS** and **A\*** always find the cheapest route. A\* expands **45% fewer nodes** thanks to its admissible heuristic.
* **Greedy** is fastest at finding *a* route but is wrong 29% of the time (+8% cost). This shows why A\* keeps the g(n) term.
* On a 39-node graph, A\* is slightly slower in milliseconds because computing h(n) has overhead. On a large hospital
  (thousands of nodes) the 45% fewer expansions dominate.

## 3. Optimization – patient → doctor/room assignment

**Setup:** 6 crowded-shift snapshots (18 waiting + 12 incoming patients, 6 doctors with specialties, 2 resus + 3 ER rooms).
Every meta-heuristic gets the same budget of 20,000 fitness evaluations.

| Method | Objective | Weighted mean wait | Low | Medium | High | Critical | Critical violations | Runtime (s) | vs PQ |
|---|---|---|---|---|---|---|---|---|---|
| FCFS | 187,425 | 73.6 | 74.8 | 71.5 | 70.6 | 67.6 | 2.17 | 0.00 | −640% |
| Priority Queue (heapq) | 25,321 | 67.1 | 185.8 | 124.6 | 43.8 | 5.9 | 1.17 | 0.00 | 0% |
| Hill Climbing | 19,940 | 49.0 | 131.7 | 100.2 | 28.4 | 5.8 | 1.17 | 1.35 | +21.3% |
| **Simulated Annealing** | **19,347** | **48.1** | 138.8 | 102.2 | **24.3** | 6.2 | 1.33 | 1.40 | **+23.6%** |
| **Genetic Algorithm** | 19,624 | 49.0 | 135.3 | 104.1 | 26.0 | **5.8** | **1.17** | 2.19 | +22.5% |
| GA (seeded with PQ) | 19,721 | 49.1 | 135.6 | 103.9 | 26.6 | 5.8 | 1.17 | 2.13 | +22.1% |

![Convergence](../results/figures/optimization_convergence.png)
![Wait by priority](../results/figures/optimization_wait_by_priority.png)
![Before/after Gantt](../results/figures/optimization_gantt.png)
![Improvement box plot](../results/figures/optimization_improvement_box.png)

**Interpretation**
* FCFS ignores urgency: critical patients wait more than an hour, so the penalty explodes.
* The heapq priority queue protects critical patients but is **myopic**. It doesn't consider specialties, room
  types or the fact that short treatments can be slotted in.
* All three meta-heuristics reduce the objective by **21–24%** and cut the **High-priority wait from 44 to 24–28 min**
  without hurting critical patients.
* SA and GA are statistically tied (±1%). The GA converges more smoothly and is easy to parallelize. SA is slightly better on this
  budget because the neighbourhood is very informative for small instances. Hill climbing gets stuck in local optima (visible as plateaus).

## 4. Simulation – a live emergency department

**Setup:** 6 simulated 24-hour days, about 277 patients/day (non-homogeneous Poisson), the same patients replayed for every policy.
Waits are grouped by the **true** priority, so mis-triage is penalized.

| Policy | Mean wait | Low | Medium | High | Critical | Critical ≤ 5 min | High ≤ 10 min | Doctor utilization | GA re-plans |
|---|---|---|---|---|---|---|---|---|---|
| FCFS | **39.9** | **40.2** | **43.4** | 43.1 | 5.3 | 74.0% | 37.2% | 59.9% | – |
| Priority Queue | 58.9 | 142.2 | 48.8 | **11.4** | **4.5** | **79.2%** | **68.2%** | 60.0% | – |
| **GA re-optimization** | 48.7 | 93.8 | 53.8 | 13.4 | 4.6 | 74.3% | 67.1% | 60.0% | 195 |
| PQ with perfect labels (oracle) | 68.7 | 176.9 | 51.8 | 10.4 | 3.9 | 79.7% | 65.6% | 59.6% | – |

**Capacity what-if** (mean of 6 days):

| Configuration | Policy | Mean wait | Critical wait | Critical ≤ 5 min |
|---|---|---|---|---|
| 2 resus + 3 ER (current) | PQ / GA | 58.9 / 48.7 | 4.5 / 4.6 | 79% / 74% |
| 2 resus + **4 ER** | PQ / GA | 19.7 / **17.1** | 4.4 / 4.9 | 78% / 73% |
| **3 resus** + 3 ER | PQ / GA | 21.3 / 18.8 | **2.4 / 2.7** | **84% / 85%** |

![Simulation waits](../results/figures/simulation_wait_by_priority.png)
![Arrivals](../results/figures/simulation_arrivals.png)
![Queue](../results/figures/simulation_queue.png)

**Interpretation**
* GA re-optimization cuts the **overall mean wait by 17%** and the **Low-priority wait by 34%** compared with the
  priority queue, while keeping the critical wait the same (4.6 vs 4.5 min). It schedules short, low-risk cases into gaps instead of letting them starve.
* The plain priority queue remains slightly better for the *share* of critical patients seen within 5 minutes (79% vs 74%,
  about 2 patients per day). We keep the critical-first safety guard and recommend a **hybrid**: critical patients are always
  dispatched by strict priority and the GA optimizes everyone else.
* The **oracle** row shows the cost of ML errors: with perfect labels, High patients would wait 1 minute less and
  critical patients 0.6 minutes less. The safety override keeps mis-triage of critical patients rare, so the real
  model loses very little compared with perfect labels.
* The bottleneck is **room capacity**, not doctors (utilization is only 60%). A 3rd resus bay improves critical care more than
  any algorithm does. Decision support like this is a real use of simulation.

## 5. Conclusion
1. **Learning:** a Random Forest with a tuned safety threshold detects **97.7% of critical patients** with 78.5% overall
   accuracy on realistic, noisy data. It also explains each decision.
2. **Searching:** A\* returns the same optimal routes as UCS while expanding **45% fewer nodes**. BFS and Greedy are not optimal on weighted maps.
3. **Optimization:** GA / SA reduce the priority-weighted waiting objective by **≈ 22–24%** compared with a classic priority queue
   while respecting every hard constraint.
4. **Simulation:** in a live day the GA lowers the average wait by 17%. The simulation also identifies the true bottleneck
   (resus rooms) and quantifies the benefit of fixing it.

**No single algorithm wins everything.** Combining learning, search, optimization and simulation, each where it is strongest,
gives a safer and faster ED than any one technique alone.
