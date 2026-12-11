"""Arabic translations of the interface. Keys are the exact English strings used in the code.
Technical terms (A*, GA, FCFS, SpO2 ...) stay in English so they match the slides and the code."""

HEURISTIC_EN = """
`h(n) = min over available goals g of [ straight-line distance(n, g) + 25 × |floor(n) − floor(g)| ]`

* Every corridor costs **≥** its straight-line length (congestion factor ≥ 1).
* Changing one floor costs exactly 25 (elevator), and elevators of a shaft share the same x/y.
* So no real path is cheaper than *h* → **admissible** (and consistent) → A* is optimal.
"""

HEURISTIC_AR = """
`h(n) = min over available goals g of [ straight-line distance(n, g) + 25 × |floor(n) − floor(g)| ]`

* تكلفة أي ممر **أكبر من أو تساوي** طوله بخط مستقيم (معامل الزحمة ≥ 1).
* الانتقال لدور تاني تكلفته 25 بالظبط (أسانسير)، وكل أسانسيرات العمود الواحد في نفس المكان x/y.
* يبقى مفيش طريق حقيقي أرخص من *h* → الـ heuristic **admissible** (و consistent) → يبقى A* بيطلع أقصر طريق.
"""

AR = {
    HEURISTIC_EN: HEURISTIC_AR,

    # ------------------------------------------------------------ shared / sidebar
    "+10 min": "+١٠ دقائق",
    "+30 min": "+٣٠ دقيقة",
    "Fast-forward the ED clock during a demo.": "قدّم ساعة الطوارئ أثناء العرض.",
    "First launch: generating the dataset and training the model (~1 min)...": "أول تشغيل: بنجهّز الداتا وندرّب الموديل (حوالي دقيقة)...",
    "Patients in the waiting room": "المرضى في صالة الانتظار",
    "🔴 {n} critical patient(s) waiting!": "🔴 في {n} مريض حالته حرجة منتظر!",

    # ------------------------------------------------------------ common words / columns
    "ID": "الكود", "Name": "الاسم", "Age": "السن", "Priority": "الأولوية", "Confidence": "الثقة",
    "Specialty": "التخصص", "Waiting (min)": "الانتظار (دقيقة)", "Red flags": "علامات خطر", "Status": "الحالة",
    "Waiting": "منتظرين", "In treatment": "تحت العلاج", "Discharged": "خرجوا", "Doctor": "الطبيب",
    "Patient": "المريض", "Free at": "يفضى الساعة", "Room": "الغرفة", "Type": "النوع", "Method": "الطريقة",
    "Objective": "دالة الهدف", "Weighted mean wait": "متوسط الانتظار الموزون", "Critical violations": "تأخير الحرجين",
    "High violations": "تأخير العاليين", "patient": "المريض", "priority": "الأولوية", "specialty": "التخصص",
    "doctor": "الطبيب", "room": "الغرفة", "planned_start_min": "يبدأ بعد (دقيقة)",
    "expected total wait (min)": "إجمالي الانتظار المتوقع (دقيقة)", "Ends at": "ينتهي الساعة",
    "Algorithm": "الخوارزمية", "Goal reached": "الهدف اللي وصل له", "Path cost": "تكلفة الطريق", "Hops": "عدد الخطوات",
    "Nodes expanded": "العقد اللي اتفتحت", "Max frontier": "أكبر frontier", "Time (ms)": "الوقت (ms)",
    "Optimal?": "الأمثل؟", "Time (s)": "الوقت (ثانية)", "vs PQ": "مقارنة بالـ PQ", "Policy": "السياسة",
    "Patients": "المرضى", "Mean wait": "متوسط الانتظار", "Critical ≤5 min (%)": "حرج ≤ ٥ دقائق (%)",
    "High ≤10 min (%)": "عالي ≤ ١٠ دقائق (%)", "Doctor util. (%)": "استغلال الأطباء (%)", "GA re-plans": "مرات إعادة التخطيط",
    "predicted": "المتوقعة", "true": "الحقيقية", "waited": "انتظر", "Treating": "بيعالج", "— free —": "— فاضي —",
    "Wait {p}": "انتظار {p}",
    # results tables (CSV headers)
    "model": "الموديل", "accuracy": "الدقة", "macro_precision": "macro precision", "macro_recall": "macro recall",
    "macro_f1": "macro F1", "critical_precision": "precision الحرج", "critical_recall": "recall الحرج",
    "critical_f1": "F1 الحرج", "under_triage_rate": "نسبة تقليل الأولوية", "over_triage_rate": "نسبة رفع الأولوية",
    "cv_macro_f1_mean": "متوسط CV macro F1", "cv_macro_f1_std": "انحراف CV", "train_time_s": "وقت التدريب (ث)",
    "algorithm": "الخوارزمية", "queries": "عدد الاستعلامات", "mean_path_cost": "متوسط تكلفة الطريق",
    "mean_hops": "متوسط الخطوات", "mean_nodes_expanded": "متوسط العقد المفتوحة", "mean_max_frontier": "متوسط أكبر frontier",
    "mean_time_ms": "متوسط الوقت (ms)", "optimal_rate_pct": "نسبة الحل الأمثل %", "mean_extra_cost_pct": "التكلفة الزيادة %",
    "method": "الطريقة", "objective": "دالة الهدف", "weighted_mean_wait": "متوسط الانتظار الموزون", "mean_wait": "متوسط الانتظار",
    "mean_wait_Low": "انتظار المنخفضة", "mean_wait_Medium": "انتظار المتوسطة", "mean_wait_High": "انتظار العالية",
    "mean_wait_Critical": "انتظار الحرجة", "max_wait_Critical": "أقصى انتظار للحرجة", "critical_violations": "تأخير الحرجين",
    "high_violations": "تأخير العاليين", "makespan": "وقت إنهاء الكل", "runtime_s": "وقت التشغيل (ث)",
    "improvement_vs_PQ_pct": "التحسن عن PQ %", "policy": "السياسة", "patients": "المرضى",
    "critical_within_5min_pct": "حرج ≤ ٥ دقائق %", "high_within_10min_pct": "عالي ≤ ١٠ دقائق %",
    "p90_wait_Critical": "انتظار الحرج (P90)", "doctor_utilization_pct": "استغلال الأطباء %", "replans": "إعادة التخطيط",
    "ga_time_s": "وقت الـ GA (ث)",

    # method / policy names
    "FCFS": "FCFS (أول من يصل)", "Priority Queue": "Priority Queue (طابور أولوية)", "Hill Climbing": "Hill Climbing",
    "Simulated Annealing": "Simulated Annealing", "Genetic Algorithm": "Genetic Algorithm (GA)",
    "GA re-optimization": "GA مع إعادة تخطيط", "Priority Queue (oracle)": "Priority Queue (بالأولوية الحقيقية)",

    # ------------------------------------------------------------ Home
    "🏥 MediTriage – Smart Patient Prioritization": "🏥 MediTriage – نظام ذكي لترتيب أولوية المرضى",
    "AI-powered emergency department: **Learning** (triage classifier) · **Searching** (A\\* in-hospital routing) · **Optimization** (GA scheduling) · **Simulation** (Poisson arrivals)":
        "طوارئ بالذكاء الاصطناعي: **التعلّم** (موديل تحديد الأولوية) · **البحث** (A\\* لتوجيه المريض جوه المستشفى) · **التحسين** (جدولة بالـ GA) · **المحاكاة** (وصول المرضى بتوزيع Poisson)",
    "Critical / High": "حرج / عالي",
    "Free doctors": "أطباء فاضيين",
    "Avg wait (min)": "متوسط الانتظار (دقيقة)",
    "🚨 High-priority alerts": "🚨 تنبيهات الحالات العاجلة",
    "({priority}, {specialty}) has waited <b>{waited} min</b> (target ≤ {target} min).":
        "({priority}، {specialty}) مستني بقاله <b>{waited} دقيقة</b> (المفروض ≤ {target} دقيقة).",
    "📋 Live priority queue": "📋 طابور الأولوية الحالي",
    "The waiting room is empty. Register a patient from the sidebar pages.": "صالة الانتظار فاضية. سجّل مريض من الصفحات اللي في الشريط الجانبي.",
    "👩‍⚕️ Doctor & room status": "👩‍⚕️ حالة الأطباء والغرف",
    "🔴 Busy": "🔴 مشغول", "🟢 Free": "🟢 فاضي",
    "🗺️ Hospital map": "🗺️ خريطة المستشفى",
    "Latest route: **{id}** → {dest} (cost {cost} m-eq) via A\\*": "آخر مسار: **{id}** ← {dest} (التكلفة {cost}) باستخدام A\\*",
    "📊 Queue composition": "📊 توزيع الطابور",
    "**Pages** (sidebar): 1 Patient Registration · 2 Live Queue & Assignment · 3 Hospital Routing · 4 Scheduling Optimizer · 5 ED Simulation · 6 Results & Statistics":
        "**الصفحات** (في الشريط الجانبي): ١ تسجيل مريض · ٢ الطابور والتوزيع · ٣ التوجيه جوه المستشفى · ٤ معمل الجدولة · ٥ محاكاة يوم طوارئ · ٦ النتائج والإحصائيات",
    "Clock: {clock} · Course CSC 2105 – Egyptian Chinese University": "الساعة: {clock} · مادة CSC 2105 – الجامعة المصرية الصينية",

    # ------------------------------------------------------------ 1 Registration
    "🩺 Patient registration & AI triage": "🩺 تسجيل مريض وتحديد أولويته بالذكاء الاصطناعي",
    "Enter the patient's data. The Random Forest predicts the priority instantly; a safety override flags Critical whenever P(Critical) is above the tuned threshold.":
        "دخّل بيانات المريض. موديل الـ Random Forest بيتوقع الأولوية فورًا، ولو احتمال إن الحالة حرجة أكبر من الحد المضبوط، بيتعامل معاها كـ Critical احتياطيًا (safety override).",
    "Quick-fill example (for demos)": "مثال جاهز (للعرض)",
    "— empty form —": "— فورم فاضي —",
    "Minor injury (sprained ankle)": "إصابة بسيطة (التواء كاحل)",
    "Chest pain, 64-year-old": "ألم في الصدر، راجل ٦٤ سنة",
    "Septic shock": "صدمة تسممية (Septic shock)",
    "Stroke symptoms": "أعراض جلطة في المخ",
    "High fever child": "طفل عنده سخونية عالية",
    "**Patient**": "**المريض**", "Full name": "الاسم بالكامل", "Gender": "النوع",
    "Arrived by ambulance": "وصل بالإسعاف", "Consciousness (AVPU)": "مستوى الوعي (AVPU)",
    "**Vital signs**": "**العلامات الحيوية**", "Heart rate (bpm)": "النبض (نبضة/دقيقة)",
    "Systolic BP (mmHg)": "الضغط الانقباضي (mmHg)", "Diastolic BP (mmHg)": "الضغط الانبساطي (mmHg)",
    "Temperature (°C)": "الحرارة (°م)", "SpO2 (%)": "تشبع الأكسجين SpO2 (%)",
    "Respiratory rate (/min)": "معدل التنفس (/دقيقة)", "**Symptoms & pain**": "**الأعراض والألم**",
    "Pain level (0–10)": "درجة الألم (٠–١٠)", "Symptoms": "الأعراض", "🔍 Predict priority": "🔍 توقّع الأولوية",
    "Chest pain": "ألم في الصدر", "Shortness of breath": "ضيق تنفس", "Fever": "سخونية", "Bleeding": "نزيف",
    "Trauma / injury": "حادثة / إصابة", "Abdominal pain": "ألم في البطن", "Headache": "صداع",
    "Vomiting": "ترجيع", "Dizziness": "دوخة", "One-sided weakness / facial droop": "ضعف في ناحية واحدة / ميل في الوش",
    "#### Predicted priority": "#### الأولوية المتوقعة", "Model confidence": "ثقة الموديل",
    "⚠️ Safety override: P(Critical) exceeded the threshold, so the patient is escalated to Critical.":
        "⚠️ تصعيد احتياطي: احتمال إن الحالة حرجة عدّى الحد، فاتعاملت كـ Critical.",
    "**Specialty:** {s}  \n**Destination:** {d}": "**التخصص:** {s}  \n**يروح على:** {d}",
    "**Red flags:**": "**علامات خطر:**",
    "#### Class probabilities": "#### احتمال كل أولوية", "Probability": "الاحتمال",
    "#### Why? (features that drove the decision)": "#### ليه؟ (إيه اللي أثّر في القرار)",
    "Drop in probability if this were normal": "الاحتمال هيقل قد إيه لو القيمة دي كانت طبيعية",
    "All values are normal – nothing pushes the priority up.": "كل القيم طبيعية، مفيش حاجة بتعلّي الأولوية.",
    "Decision Tree rules followed for this patient (interpretable model)": "قواعد الـ Decision Tree اللي اتطبقت على المريض ده (موديل سهل التفسير)",
    "➕ Add to the live queue and route the patient (A*)": "➕ ضيف المريض للطابور ووجّهه بالـ A*",
    "{id} added to the queue as **{p}**.": "{id} اتضاف للطابور بأولوية **{p}**.",
    "**Route:** {r}  \nCost: {c} metre-equivalents": "**المسار:** {r}  \nالتكلفة: {c} (متر مكافئ)",
    "No available department of that type right now – patient stays in the ER.": "مفيش قسم من النوع ده فاضي دلوقتي، المريض هيفضل في الطوارئ.",
    # explanation feature names (learning/predict.py PRETTY)
    "Heart rate": "النبض", "Systolic BP": "الضغط الانقباضي", "Diastolic BP": "الضغط الانبساطي",
    "Temperature": "الحرارة", "SpO2": "تشبع الأكسجين", "Respiratory rate": "معدل التنفس", "Pain level": "درجة الألم",
    "Trauma": "حادثة", "One-sided weakness": "ضعف في ناحية واحدة",
    # departments (search/hospital_graph.py DEPARTMENT_KINDS)
    "ER treatment room": "غرفة علاج طوارئ", "Resuscitation room": "غرفة إنعاش", "Trauma bay": "غرفة الحوادث",
    "Radiology (X-ray / CT)": "الأشعة (X-ray / CT)", "Laboratory": "المعمل", "Cardiology": "القلب",
    "Neurology / Stroke unit": "المخ والأعصاب / وحدة الجلطات", "Operating room": "غرفة العمليات",
    "Intensive care unit": "العناية المركزة", "General ward": "عنبر عام",

    # ------------------------------------------------------------ 2 Live queue
    "📋 Live queue & optimized assignment": "📋 الطابور الحالي والتوزيع الأمثل",
    "The heapq priority queue shows who is most urgent. The Genetic Algorithm plans the whole waiting room at once: which doctor and which room, in which order.":
        "طابور الأولوية (heapq) بيوضح مين الأكثر استعجالًا. والـ Genetic Algorithm بيخطط لصالة الانتظار كلها مرة واحدة: أنهي طبيب، وأنهي غرفة، وبأي ترتيب.",
    "Waiting room – {n} patient(s)": "صالة الانتظار – {n} مريض",
    "No one is waiting.": "مفيش حد منتظر.",
    "GA population": "حجم الـ population في الـ GA", "GA generations": "عدد الأجيال (generations)",
    "🧬 Optimize assignments (GA)": "🧬 احسب أحسن توزيع (GA)",
    "Running GA vs baselines...": "بنشغّل الـ GA ونقارنه بالطرق العادية...",
    "▶️ Start treatments due now": "▶️ ابدأ علاج اللي عليهم الدور دلوقتي",
    "{n} treatment(s) started.": "بدأ علاج {n} مريض.",
    "Nobody is due right now – use the sidebar clock to fast-forward, then re-optimize.": "مفيش حد عليه الدور دلوقتي. قدّم الساعة من الشريط الجانبي وبعدين احسب التوزيع تاني.",
    "Optimized plan": "الخطة المحسّنة",
    "Planned schedule (Gantt)": "الجدول المخطط (Gantt)",
    "GA convergence": "تقارب الـ GA", "generation": "الجيل", "best objective": "أحسن قيمة لدالة الهدف",
    "No patient in treatment.": "مفيش مريض تحت العلاج.",

    # ------------------------------------------------------------ 3 Routing
    "🗺️ In-hospital routing (search)": "🗺️ التوجيه جوه المستشفى (البحث)",
    "The hospital is a weighted graph (3 floors, 2 elevator shafts). Each algorithm looks for the nearest AVAILABLE department of the requested type. Orange nodes = expanded by the algorithm, red line = final path.":
        "المستشفى عبارة عن weighted graph (٣ أدوار وعمودين أسانسير). كل خوارزمية بتدوّر على أقرب قسم **فاضي** من النوع المطلوب. النقط البرتقاني = العقد اللي الخوارزمية فتحتها، والخط الأحمر = المسار النهائي.",
    "Start": "البداية", "Target department": "القسم المطلوب", "Show on map": "اعرض على الخريطة",
    "🛏️ Department occupancy (make a unit full to force re-routing)": "🛏️ إشغال الأقسام (املا قسم عشان تجبر الخوارزمية تدوّر على غيره)",
    "Every department of this type is full – no goal available.": "كل الأقسام من النوع ده مليانة، مفيش هدف متاح.",
    "**Available goals:** ": "**الأهداف المتاحة:** ",
    "**{algo} path:** {path}": "**مسار {algo}:** {path}",
    "ℹ️ How the heuristic works": "ℹ️ الـ heuristic بيشتغل إزاي",

    # ------------------------------------------------------------ 4 Optimizer
    "⚙️ Scheduling optimizer lab": "⚙️ معمل الجدولة (Optimization)",
    "A crowded-shift snapshot built from real dataset rows: patients already waiting + pre-announced ambulance arrivals, 6 doctors with specialties, 2 resus + 3 ER rooms.":
        "لقطة من شيفت زحمة مبنية من بيانات الداتا: مرضى منتظرين + إسعافات جاية متبلّغ عنها، و٦ أطباء بتخصصات، وغرفتين إنعاش و٣ غرف طوارئ.",
    "w = 10 (Critical), 5 (High), 2 (Medium), 1 (Low). Specialty and room capacity are guaranteed by the decoder (hard constraints).":
        "الأوزان: ١٠ للحرج، ٥ للعالي، ٢ للمتوسط، ١ للمنخفض. الـ decoder بيضمن إن التخصص وسعة الغرف مظبوطين دايمًا (hard constraints).",
    "### Scenario": "### السيناريو", "Scenario seed": "رقم السيناريو (seed)", "Patients already waiting": "مرضى منتظرين بالفعل",
    "Incoming in next hour": "جايين خلال الساعة الجاية", "### Budget": "### الميزانية", "Fitness evaluations": "عدد مرات تقييم الحل",
    "🚀 Run all methods": "🚀 شغّل كل الطرق", "Optimizing...": "بنحسب أحسن حل...",
    "Convergence (best objective)": "التقارب (أحسن قيمة لدالة الهدف)",
    "Mean wait (min)": "متوسط الانتظار (دقيقة)", "Mean wait per priority": "متوسط الانتظار لكل أولوية",
    "Show schedule of": "اعرض جدول", "{m} – schedule per doctor (08:00 = now)": "{m} – جدول كل طبيب (٨:٠٠ = دلوقتي)",
    "Choose a scenario in the sidebar and press **Run all methods**.": "اختار سيناريو من الشريط الجانبي واضغط **شغّل كل الطرق**.",

    # ------------------------------------------------------------ 5 Simulation
    "⏱️ Simulated emergency-department day": "⏱️ محاكاة يوم كامل في الطوارئ",
    "Arrivals follow a non-homogeneous Poisson process; every patient is triaged by the ML model; the dispatch policy decides who is treated next. Same patients are replayed for every policy, so the comparison is fair.":
        "وصول المرضى ماشي بتوزيع Poisson معدله بيتغير على مدار اليوم، وكل مريض الموديل بيحدد أولويته، والسياسة المختارة بتقرر مين يدخل الأول. نفس المرضى بيتعادوا مع كل سياسة، فالمقارنة عادلة.",
    "### Simulation settings": "### إعدادات المحاكاة", "Day seed": "رقم اليوم (seed)", "Hours to simulate": "عدد الساعات",
    "Load (× base arrival rate)": "الضغط (× معدل الوصول العادي)", "### What-if capacity": "### لو غيّرنا الإمكانيات",
    "Doctors": "الأطباء", "Resus rooms": "غرف الإنعاش", "General ER rooms": "غرف الطوارئ العادية", "Policies": "السياسات",
    "▶️ Run simulation": "▶️ شغّل المحاكاة", "Simulating...": "بنعمل المحاكاة...",
    "Waiting times in minutes, grouped by the TRUE priority (so mis-triage is penalised).": "أوقات الانتظار بالدقايق، ومتقسّمة حسب الأولوية **الحقيقية** (يعني لو الموديل غلط في الأولوية بيتحاسب).",
    "Waiting-room size": "عدد المنتظرين", "Hour": "الساعة", "Poisson arrivals per hour": "الوصول في الساعة (Poisson)",
    "🔁 Replay a moment of the day": "🔁 ارجع للحظة معينة في اليوم", "Policy": "السياسة",
    "Time (minutes since start)": "الوقت (دقايق من البداية)", "Critical waiting": "حرجين منتظرين",
    "**Waiting room**": "**صالة الانتظار**", "**Doctors**": "**الأطباء**", "Doctor utilization": "استغلال الأطباء",
    "Dynamic re-optimization log ({n} critical arrivals)": "سجل إعادة التخطيط ({n} حالة حرجة وصلت)",
    "Set the parameters in the sidebar and press **Run simulation**. Try 3 resus rooms to see how many more critical patients are seen within 5 minutes.":
        "اظبط الإعدادات من الشريط الجانبي واضغط **شغّل المحاكاة**. جرّب ٣ غرف إنعاش وشوف عدد الحالات الحرجة اللي بتتشاف في أقل من ٥ دقايق بيزيد قد إيه.",

    # ------------------------------------------------------------ 6 Results
    "📊 Results & statistics": "📊 النتائج والإحصائيات",
    "Generated by `python run_all.py` (fixed seeds → reproducible).": "اتعملت بـ `python run_all.py` (seeds ثابتة، فالنتايج بتطلع نفسها كل مرة).",
    "{name} not found – run `python run_all.py` first.": "الملف {name} مش موجود، شغّل `python run_all.py` الأول.",
    "🧠 Learning": "🧠 التعلّم", "🔎 Searching": "🔎 البحث", "🧬 Optimization": "🧬 التحسين", "⏱️ Simulation": "⏱️ المحاكاة",
    "Test set = 20% stratified hold-out (1,600 patients)": "بيانات الاختبار = ٢٠٪ متقسمة بالتساوي (١٦٠٠ مريض)",
    "Averages over random routing queries": "متوسطات على استعلامات توجيه عشوائية",
    "Averages over 6 random ED snapshots": "متوسطات على ٦ لقطات عشوائية من الطوارئ",
    "Averages over 6 simulated 24-hour days": "متوسطات على ٦ أيام محاكاة (٢٤ ساعة)",
}
