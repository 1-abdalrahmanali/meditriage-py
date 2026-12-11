# Examiner Q&A – model answers

Answer in English in the discussion. The **بالمصري** line under each answer explains the idea in Egyptian Arabic so every member understands it, not just memorizes it.
Numbers come from `results/` (run `python run_all.py` to reproduce them).

---

## A. General (Member 1)

**Q1. Where exactly are Searching, Learning and Optimization in your project?**
Learning = the Random Forest that classifies priority from vitals/symptoms (`learning/`). Searching = BFS/UCS/A\* on the hospital
graph to route the patient to the nearest available department (`search/`). Optimization = Genetic Algorithm / Simulated
Annealing / Hill Climbing to assign patients to doctors and rooms minimizing weighted waiting time (`optimization/`).
Bonus: probability (Poisson arrivals) in a discrete-event simulation (`simulation/`).
> **بالمصري:** التعلّم = الموديل اللي بيحدد أولوية المريض، البحث = A\* اللي بيوصّل المريض لأقرب قسم فاضي، التحسين = الـ GA اللي بيوزّع المرضى على الدكاترة والأوض. وزيادة: محاكاة بتوزيع بواسون.

**Q2. How do the components connect?**
Registration → the ML model predicts priority + specialty → A\* routes to the department → the patient enters the queue → the GA
schedules the whole queue → the simulation runs this loop over a full day.
> **بالمصري:** كل جزء خرجه بيدخل في اللي بعده: الأولوية من الموديل هي الوزن في الـ GA، والتخصص بيحدد القسم اللي A\* بيدور عليه.

**Q3. Why is this an AI problem and not just sorting?**
Priority is not given, it must be *learned* from noisy data. The route must be *searched* in a graph with changing availability.
The assignment is a combinatorial problem (30 patients → 30! orders × doctor choices) that cannot be enumerated, so we need meta-heuristics.
> **بالمصري:** الترتيب البسيط بيفترض إن الأولوية معروفة، إحنا بنستنتجها. وعدد احتمالات الجدولة أكبر من إننا نجرّبها كلها.

**Q4. How can we be sure the results are reproducible?**
All seeds are fixed (`SEED = 42`), and `python run_all.py` regenerates every table and chart. 49 automated tests check correctness.
> **بالمصري:** أي حد يشغّل `run_all.py` هيطلع له نفس الأرقام بالظبط.

## B. Data (Member 2)

**Q5. Why synthetic data? Isn't that cheating?**
Public triage datasets (KTAS on Kaggle) need an account and licence terms and are small. We generated data from published triage logic
(ESI / Manchester) and *deliberately* added noise, missing values, label disagreement and a hidden comorbidity, so the task is not
trivial (80% accuracy, not 100%). Every step is documented in `data/DATASET.md`, and the code accepts a real CSV with the same columns.
> **بالمصري:** الداتا مش عشوائية، معمولة بقواعد طبية حقيقية، وحطينا فيها دوشة وقيم ناقصة عشان تبقى واقعية.

**Q6. How did you make sure the model doesn't just memorize your rules?**
Labels use the *true* physiology, but the model sees *noisy measurements*. Five percent of labels are flipped to an adjacent class, and a hidden comorbidity
(not a feature) raises urgency. That's why even the best model reaches ~80%.
> **بالمصري:** الموديل بيشوف القياسات بغلطها، والليبل متحسب من القيم الحقيقية، فمستحيل يحفظ القاعدة.

**Q7. How is the class imbalance handled?**
Critical = 5.5%. We use a stratified split, `class_weight="balanced"`, macro-averaged metrics, critical recall as a key metric, and a tuned
decision threshold for Critical.
> **بالمصري:** الحالات الحرجة قليلة، فإدّيناها وزن أكبر وبنقيس الـ recall بتاعها لوحده.

**Q8. How are missing values handled?**
Median imputation inside the sklearn Pipeline, so it is fitted on training folds only (no data leakage).
> **بالمصري:** بنملا القيمة الناقصة بالوسيط، وده جوه الـ pipeline عشان مايحصلش تسريب من الـ test.

**Q9. What are the features?**
21 features: age, gender, ambulance arrival, 6 vitals (HR, SBP, DBP, temperature, SpO2, RR), pain 0–10, consciousness (AVPU 0–3)
and 10 symptom flags.
> **بالمصري:** ٢١ خاصية: السن والعلامات الحيوية والألم ومستوى الوعي و١٠ أعراض.

## C. Learning (Members 3–4)

**Q10. Why Random Forest over a single Decision Tree?**
A single tree has high variance: small changes in noisy vitals change the splits. A Random Forest averages 300 trees trained on bootstrap samples
with random feature subsets (bagging + decorrelation), which reduces variance. Result: accuracy 0.80 vs 0.70, macro-F1 0.80 vs 0.72.
> **بالمصري:** شجرة واحدة بتتأثر بأي دوشة، ٣٠٠ شجرة بيصوّتوا مع بعض فالغلط بيقل.

**Q11. Then why keep the Decision Tree?**
For interpretability: we show its IF-THEN path for each patient and the tree diagram. Its first split is "consciousness ≤ 0.5", which is clinically sensible.
> **بالمصري:** الشجرة بنستخدمها للشرح، الدكتور يقدر يقرا القاعدة بنفسه.

**Q12. What do accuracy, precision, recall and F1 mean here?**
Accuracy = share of all patients classified correctly. Precision(Critical) = of those we called critical, how many really were. Recall(Critical) =
of the truly critical, how many we caught. F1 = harmonic mean of precision and recall. Macro = average over the 4 classes, so the small Critical class counts equally.
> **بالمصري:** الـ recall للحالات الحرجة أهم حاجة: كام واحد حرج فعلًا إحنا مسكناه.

**Q13. Why is recall on Critical more important than accuracy?**
Errors are asymmetric. Calling a stable patient critical (over-triage) wastes a few minutes of resources. Calling a critical patient stable (under-triage) can be fatal.
> **بالمصري:** إنك تفتكر واحد سليم إنه حرج أرحم بكتير من إنك تسيب واحد حرج يستنى.

**Q14. Explain the critical override threshold.**
Normally we predict the class with the highest probability. We instead predict Critical whenever P(Critical) ≥ 0.18. The threshold was
chosen on 5-fold out-of-fold training predictions: the value with the best critical recall while critical precision stays ≥ 0.6.
Test result: critical recall 0.79 → **0.977** (2 misses out of 87), accuracy 0.80 → 0.785.
> **بالمصري:** لو احتمال إنه حرج ١٨٪ أو أكتر بنعتبره حرج. خسرنا ١.٣٪ دقة بس كسبنا إننا بنمسك ٩٨٪ من الحالات الحرجة.

**Q14a. After the override, critical precision is only 59%. Isn't that bad?**
It is a deliberate trade-off. Precision 59% means about 4 in 10 "Critical" alerts are false alarms; recall 98% means we miss only 2 of 87 truly critical patients.
A false alarm costs a doctor a few minutes; a missed critical patient can die. Real triage systems are tuned the same way (over-triage is accepted to keep under-triage low).
The threshold rule (precision ≥ 0.6 on training folds) stops the model from calling everyone Critical.
> **بالمصري:** آه في إنذارات كاذبة أكتر، بس ده مقصود. إنك تكشف على واحد سليم بسرعة أرخص بكتير من إنك تسيب واحد حرج يموت.

**Q15. How did you avoid overfitting?**
Separate test set never used for tuning, 5-fold CV for model selection, `min_samples_leaf` and depth limits, and comparison of CV score (0.818) with test score (0.802): they are close.
> **بالمصري:** الـ test متلمسش غير في الآخر، والـ CV قريب من الـ test يبقى مفيش overfitting.

**Q16. Why did KNN perform badly on Critical?**
Critical cases are rare and scattered in feature space, so their 15 nearest neighbours are mostly non-critical. KNN also suffers from irrelevant features and needs scaling.
Critical recall was only 0.45.
> **بالمصري:** الحالات الحرجة قليلة، فجيرانها الأقرب معظمهم مش حرجين، فالـ KNN بيصوّت غلط.

**Q17. How do you explain a single prediction?**
For each abnormal feature we reset it to a normal value and measure how much the probability of the predicted class drops ("what-if-normal"
counterfactual). The biggest drops are the reasons. We also show the decision path of the tree and a list of red flags.
> **بالمصري:** بنسأل: لو الضغط كان طبيعي، احتمال إنه حرج كان هيقل قد إيه؟ اللي بيفرق أكتر هو السبب.

**Q18. What is feature importance and which features matter most?**
Gini importance = total impurity reduction from splits on that feature. Permutation importance = drop in F1 when the feature is shuffled.
Top: heart rate, systolic BP, pain, consciousness, SpO2, age, which match real triage systems.
> **بالمصري:** أهم حاجات: النبض والضغط والألم والوعي والأكسجين، وده نفس اللي الدكاترة بيبصوا عليه.

**Q19. What is the "confidence" shown in the app?**
The Random Forest probability of the predicted class (the fraction of trees voting for it). Low confidence means a borderline case: a nurse should double-check.
> **بالمصري:** نسبة الشجر اللي صوّتت للأولوية دي. لو قليلة، الحالة على الحدود ومحتاجة مراجعة.

## D. Searching (Member 5)

**Q20. How is the hospital modelled?**
A weighted undirected graph with 39 nodes and 49 edges on 3 floors. Nodes have coordinates, floor, type, capacity and occupancy. Edge cost = corridor
length × congestion factor (≥ 1); elevator edge = 25 per floor.
> **بالمصري:** المستشفى جراف: الأوض والطرقات نودز، والممرات حواف وزنها المسافة والزحمة.

**Q21. Why A\* over BFS?**
BFS minimizes the *number of edges* and ignores distance, so it was non-optimal in 34% of queries (+3.2% cost). A\* uses g(n) + h(n), finds the
cheapest route (100% optimal) and expands 45% fewer nodes than UCS.
> **بالمصري:** الـ BFS بيعدّ الخطوات مش المسافة. الـ A\* بيوصل لأقصر طريق فعلي وبيدوّر أقل.

**Q22. Why A\* over UCS if both are optimal?**
Same path, but A\* expands 11.1 nodes on average vs 20.2 for UCS because the heuristic steers it toward the goal. On a large hospital this matters a lot.
> **بالمصري:** الاتنين بيوصلوا لنفس الطريق، بس A\* بيدوّر في نص الأماكن تقريبًا.

**Q23. What is your heuristic, and why is it admissible?**
h(n) = min over available goals of [straight-line distance + 25 × |floor difference|]. Every corridor costs ≥ its straight line (congestion ≥ 1, triangle
inequality), and each floor change costs exactly 25, so h never overestimates. Our unit test checks h(n) ≤ true cost for every node, and consistency on every edge.
> **بالمصري:** التقدير عمره ما بيبقى أكبر من التكلفة الحقيقية، لأن الخط المستقيم أقصر حاجة، والأسانسير تمنه ثابت.

**Q24. What is the difference between admissible and consistent?**
Admissible: h(n) ≤ true cost to the goal. Consistent: h(n) ≤ c(n, n') + h(n') for every edge. Consistency implies admissibility and lets graph-search A\* close nodes
safely (no re-expansion).
> **بالمصري:** المقبول = مش بيبالغ. المتّسق = مش بيبالغ حتى خطوة بخطوة، وده بيخلّينا نقفل النود من غير ما نرجعلها.

**Q25. How do you route to the "nearest *available*" department?**
Multi-goal search: the goal set contains only departments of the required type with occupied < capacity, and the heuristic is the min over those goals.
If Neurology is full, the search ends at the Stroke Unit.
> **بالمصري:** بنحط كل الأقسام الفاضية كأهداف، وأول واحد نوصله بأقل تكلفة هو الأقرب.

**Q26. Why does Greedy fail?**
It uses only h(n) and ignores the cost already paid, so it rushes toward what looks close (e.g. via the wrong elevator). It was non-optimal in 29% of queries (+8% cost).
> **بالمصري:** الطمّاع بيبص لقدّام بس ومش فارق معاه هو مشي قد إيه، فساعات ياخد طريق أطول.

**Q27. Time and space complexity?**
BFS: O(V + E). UCS/A\* with a binary heap: O((V + E) log V) in the worst case. The space is the frontier + explored set. A\* has the same worst case, but in practice expands fewer nodes.
> **بالمصري:** في أسوأ حالة نفس التعقيد، بس عمليًا A\* بيلف على نودز أقل.

## E. Optimization (Member 6)

**Q28. What exactly are you optimizing?**
Minimize Σ w·wait (w = 10/5/2/1 for Critical/High/Medium/Low) + 1000 × minutes a critical patient waits beyond 5 min + 20 × minutes a high
patient waits beyond 10 min. Subject to: specialty match, one patient per doctor and per room at a time, resus room for critical patients, one resus room reserved.
> **بالمصري:** عايزين نقلل الانتظار المتوزن بالأولوية، مع عقوبة كبيرة جدًا لو الحرج استنى أكتر من ٥ دقايق.

**Q29. How does the GA chromosome look?**
Two parts: (1) a permutation of the waiting patients (service order), (2) for each patient, one doctor from their *eligible* list.
> **بالمصري:** الكروموسوم = ترتيب المرضى + مين الدكتور لكل مريض.

**Q30. How does the fitness function work?**
The decoder takes the patients in chromosome order. Each starts at max(arrival, doctor free, room free) in the compatible room that frees first. Then we compute
the objective above. Lower = fitter.
> **بالمصري:** بنبني جدول فعلي من الكروموسوم ونحسب إجمالي الانتظار المتوزن والعقوبات. كل ما يقل كل ما يبقى أحسن.

**Q31. How do you guarantee constraints are respected?**
By construction: doctors are only chosen from eligible lists, and the decoder never overlaps a doctor or a room. So every chromosome is feasible, and we need no repair. Tests check feasibility on every schedule.
> **بالمصري:** التصميم نفسه مايسمحش بحل غلط، فمش محتاجين نصلّح حاجة.

**Q32. Explain selection, crossover and mutation.**
Tournament selection (pick 3 random, keep the best). Order crossover (OX): copy a slice of parent 1 and fill the rest in parent-2 order, so the child is still a valid
permutation. Uniform crossover for doctors. Mutation: swap two patients, move one patient, or reassign a doctor. Elitism keeps the 2 best.
> **بالمصري:** بنختار الأحسن من ٣، بنخلط ترتيب أبين بطريقة تفضل صحيحة، وبنعمل تغيير عشوائي صغير، ونحافظ على أحسن ٢.

**Q33. Why OX and not one-point crossover?**
One-point crossover on permutations creates duplicates and missing patients (invalid). OX preserves validity and the relative order of patients.
> **بالمصري:** القص العادي هيكرر مريض وينسى مريض. الـ OX بيضمن إن كل مريض موجود مرة واحدة.

**Q34. GA vs Simulated Annealing vs Hill Climbing?**
HC accepts only improvements, so it gets stuck in local optima (restarts help). SA accepts worse moves with probability e^(−Δ/T) and cools down, so it escapes local optima.
The GA keeps a population and recombines good partial schedules. Results: SA −23.6%, GA −22.5%, HC −21.3% vs PQ. GA and SA are tied within noise.
> **بالمصري:** الـ HC بيقف عند أول قمة، الـ SA بيقبل خطوة وحشة أحيانًا عشان يهرب، والـ GA بيدوّر بمجموعة حلول مع بعض.

**Q35. Why is the GA better than a priority queue if the queue already puts critical patients first?**
The queue is greedy and myopic. It doesn't consider specialties, room types or slotting short cases into gaps. The GA plans the whole schedule:
High-priority wait dropped from 44 to 26 min, objective −22.5%, with no extra harm to critical patients.
> **بالمصري:** الطابور بيبص للمريض اللي عليه الدور بس. الـ GA بيبص للجدول كله مرة واحدة.

**Q36. How did you show convergence?**
Best objective vs fitness evaluations for GA/SA/HC with the FCFS and PQ baselines as dashed lines (`optimization_convergence.png`). All methods get the same
budget (20,000 evaluations) for fairness.
> **بالمصري:** رسمنا أحسن قيمة مع عدد التقييمات، وكل الخوارزميات خدت نفس الميزانية.

**Q37. What is "seeding" the GA?**
Injecting the priority-queue solution into the initial population. With elitism, this guarantees the GA is never worse than the baseline. We use it in real-time re-planning for safety.
> **بالمصري:** بنحط حل الطابور كفرد في أول جيل، فالـ GA عمره ما هيطلع أوحش منه.

## F. Simulation (Member 7)

**Q38. Why a Poisson process?**
Patients arrive independently and at random, which is the classic assumption for arrivals. Inter-arrival times are exponential. Our rate λ(t) changes over the day (non-homogeneous) with
morning and evening peaks.
> **بالمصري:** المرضى بييجوا عشوائي ومستقلين عن بعض، وده بالظبط توزيع بواسون، والمعدل بيتغير على مدار اليوم.

**Q39. How do you sample a non-homogeneous Poisson process?**
Thinning (Lewis–Shedler): generate candidates at the maximum rate λ_max, and accept each with probability λ(t)/λ_max. A unit test checks that the mean count matches ∫λ(t)dt.
> **بالمصري:** بنولّد بأعلى معدل ونرفض بعضهم بنسبة، فيطلع المعدل المتغير المطلوب.

**Q40. How does dynamic re-optimization work?**
Event-driven: on every arrival we re-run a small GA (population 30, 40 generations, seeded with PQ, about 0.1 s) on the current waiting room with the real doctor/room free
times, and immediately when a critical patient arrives (logged). A safety guard always dispatches critical patients first.
> **بالمصري:** مع كل مريض جديد، وخصوصًا الحرج، بنعيد حساب الخطة في عُشر ثانية.

**Q41. What did the simulation show?**
Over 6 days (about 277 patients/day), GA re-optimization lowered the mean wait by 17% (48.7 vs 58.9 min) and the Low wait by 34% compared with the priority queue, with the same critical
wait (4.6 vs 4.5 min). The PQ is slightly better on "critical within 5 min" (79% vs 74%), so we recommend a hybrid.
> **بالمصري:** الـ GA قلّل الانتظار العام ١٧٪، والحرجين نفس الوقت تقريبًا. علشان كده بنقترح نظام هجين.

**Q41a. FCFS has a lower overall mean wait (39.9 min) than your GA (48.7). Isn't the GA worse?**
The overall mean treats every patient the same, which is exactly what triage must not do. FCFS gets a low mean by ignoring urgency: High patients wait 43 min under FCFS
versus 11–13 min with PQ or GA, and the GA is optimising a *weighted* objective. Judged by the weighted wait (what we minimise), the GA beats FCFS by a wide margin.
> **بالمصري:** المتوسط العادي بيساوي بين الكل. الـ FCFS متوسطه أقل لأنه بيسيب الحالات الـ High تستنى ٤٣ دقيقة. إحنا بنقيس الانتظار الموزون بالأولوية، وفيه الـ GA أحسن بكتير.

**Q41b. Then why not use the GA for everyone?**
Because in the simulation the priority queue sees slightly more critical patients within 5 min (79% vs 74%): the GA sometimes delays a critical start by a minute or two
to finish a better overall plan. So our recommendation is a **hybrid**: Critical patients by strict priority (safety first), everyone else scheduled by the GA.
> **بالمصري:** الـ PQ أحسن شوية للحرجين، والـ GA أحسن لباقي المرضى، فبنقترح نجمع الاتنين: الحرج على طول، والباقي بالـ GA.

**Q41c. Slide 2 says critical waits drop from 67 to about 6 minutes. Is that thanks to the GA?**
No, and we say so: most of that drop comes from ranking by priority at all (the priority queue alone gives 5.9 min). The GA's contribution is on top of that:
−22.5% on the weighted objective, mainly by cutting High-priority waits (44 → 26 min) without hurting Critical.
> **بالمصري:** لأ، معظم الفرق ده جاي من إننا بنرتب بالأولوية أصلًا. الـ GA بيحسّن فوق كده، وأكتر حاجة بيحسّنها انتظار الحالات الـ High (من ٤٤ لـ ٢٦ دقيقة).

**Q42. What is the real bottleneck?**
Rooms, especially resus rooms, not doctors (utilization is only 60%). With a 3rd resus room, critical ≤ 5 min goes to 85% and the mean wait drops to about 19 min. This "what-if"
analysis is decision support for hospital management.
> **بالمصري:** المشكلة في عدد غرف الإنعاش مش الدكاترة، وأوضة إنعاش زيادة بتفرق أكتر من أي خوارزمية.

**Q43. Why replay the same patients for every policy?**
Common random numbers: all policies face the identical day, so differences come from the policy, not from luck.
> **بالمصري:** كل السياسات بتتعامل مع نفس المرضى بالظبط، فالمقارنة عادلة.

## G. App & Testing (Member 8)

**Q44. How do you run the project?**
`pip install -r requirements.txt`, then `streamlit run app/Home.py`. `python run_all.py` reproduces all results, and `python -m pytest` runs 49 tests.
> **بالمصري:** أمر واحد يشغّل الأبلكيشن، وأمر واحد يطلّع كل النتايج.

**Q45. What do your tests check?**
Search: optimality vs networkx Dijkstra, admissibility and consistency of h, full departments skipped. Optimization: feasibility of every schedule (specialty, no overlaps, resus
rules), monotone convergence, reproducibility, penalty math. Learning: generator reproducibility, model sanity, critical recall ≥ 0.85. Simulation: everyone served, no overlaps,
Poisson rate. App: every page renders and the main buttons work.
> **بالمصري:** بنختبر صحة كل جزء أوتوماتيك، حتى صفحات الأبلكيشن.

**Q46. Give an example of a bug the tests found.**
Edge weights were rounded to 2 decimals, so one corridor became 0.002 cheaper than its straight line, which made the A\* heuristic *not* admissible. The admissibility test failed; we fixed it by rounding up.
> **بالمصري:** التقريب خلّى ممر أرخص من الخط المستقيم بحتة صغيرة، والتست مسكها.

**Q47. What would you add with more time?**
Real data (KTAS / MIMIC-IV-ED), gradient boosting + SHAP, multi-objective GA (NSGA-II), lab/radiology queues in the simulation, Arabic UI, and integration with the hospital system (FHIR).
> **بالمصري:** داتا حقيقية، موديلات أقوى، تحسين متعدد الأهداف، وواجهة عربي.
