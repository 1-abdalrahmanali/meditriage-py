"""LEARNING component - train and compare triage classifiers.

Pipeline
    raw features -> median imputation (missing vitals) -> [scaling] -> model

Models compared
    * Decision Tree       (interpretable, shown as a tree diagram)
    * Random Forest       (ensemble of trees, the production model)
    * Logistic Regression (linear baseline)
    * K-Nearest Neighbours (instance-based baseline)

Safety layer ("critical override")
    Missing a critical patient is the worst possible error, so after training
    we tune a probability threshold t on the *validation* split: if
    P(Critical) >= t the patient is labelled Critical even if another class
    has a higher probability.  This trades a little precision for recall on
    the Critical class.

Run:  python -m learning.train
Outputs: learning/models/triage_model.pkl, results/figures/*.png,
         results/tables/*.csv
"""
from __future__ import annotations

import json
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree

from common.config import (
    DATASET_PATH,
    FEATURES,
    FIG_DIR,
    MODEL_PATH,
    PRIORITIES,
    SEED,
    TABLE_DIR,
)
from learning.predict import apply_critical_override

CRIT = PRIORITIES.index("Critical")


def load_data():
    """Load the CSV (generate it first if it does not exist)."""
    if not DATASET_PATH.exists():
        from data.generate_dataset import main as gen
        gen()
    df = pd.read_csv(DATASET_PATH)
    X = df[FEATURES]
    y = df["priority"].map({p: i for i, p in enumerate(PRIORITIES)}).to_numpy()
    return X, y


def build_models() -> dict[str, Pipeline]:
    """Create the four candidate pipelines (all with imputation)."""
    imp = ("impute", SimpleImputer(strategy="median"))
    return {
        "Decision Tree": Pipeline([imp, ("model", DecisionTreeClassifier(
            max_depth=7, min_samples_leaf=10, class_weight="balanced", random_state=SEED))]),
        "Random Forest": Pipeline([imp, ("model", RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
            n_jobs=-1, random_state=SEED))]),
        "Logistic Regression": Pipeline([imp, ("scale", StandardScaler()), ("model", LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=SEED))]),
        "KNN (k=15)": Pipeline([imp, ("scale", StandardScaler()), ("model", KNeighborsClassifier(
            n_neighbors=15, weights="distance"))]),
    }


def metrics_row(name, y_true, y_pred, fit_s=None, cv=None) -> dict:
    """Compute the metrics we report for every model."""
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    pc, rc, fc, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[CRIT], average=None, zero_division=0)
    row = {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": p,
        "macro_recall": r,
        "macro_f1": f,
        "critical_precision": pc[0],
        "critical_recall": rc[0],
        "critical_f1": fc[0],
        # under-triage = true priority higher than predicted (dangerous)
        "under_triage_rate": float(np.mean(y_pred < y_true)),
        "over_triage_rate": float(np.mean(y_pred > y_true)),
    }
    if cv is not None:
        row["cv_macro_f1_mean"], row["cv_macro_f1_std"] = cv
    if fit_s is not None:
        row["train_time_s"] = fit_s
    return row


def tune_threshold(proba_val, y_val, min_precision=0.60):
    """Pick the P(Critical) threshold with the best critical recall while
    keeping critical precision >= ``min_precision`` (on out-of-fold data)."""
    best_t, best_r = 0.5, -1
    rows = []
    for t in np.round(np.arange(0.10, 0.61, 0.02), 2):
        pred = apply_critical_override(proba_val, t)
        p, r, _, _ = precision_recall_fscore_support(
            y_val, pred, labels=[CRIT], average=None, zero_division=0)
        rows.append({"threshold": t, "critical_precision": p[0], "critical_recall": r[0]})
        if p[0] >= min_precision and r[0] > best_r:
            best_t, best_r = float(t), r[0]
    return best_t, pd.DataFrame(rows)


def main() -> None:
    X, y = load_data()
    # 80% train / 20% test - stratified so every class keeps its proportion.
    # The test set is touched ONLY for the final evaluation.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED)
    print(f"train={len(X_train)} test={len(X_test)}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = build_models()

    # Small grid search for the Random Forest (shows hyper-parameter tuning).
    grid = GridSearchCV(
        models["Random Forest"],
        {"model__max_depth": [None, 14], "model__max_features": ["sqrt", 0.5]},
        scoring="f1_macro", cv=cv, n_jobs=-1)
    grid.fit(X_train, y_train)
    models["Random Forest"] = grid.best_estimator_
    print("RF best params:", grid.best_params_)

    from sklearn.model_selection import cross_val_score
    rows, fitted = [], {}
    for name, pipe in models.items():
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_s = time.perf_counter() - t0
        fitted[name] = pipe
        y_pred = pipe.predict(X_test)
        rows.append(metrics_row(name, y_test, y_pred, fit_s, (cv_scores.mean(), cv_scores.std())))
        print(f"{name:20s} acc={rows[-1]['accuracy']:.3f} macroF1={rows[-1]['macro_f1']:.3f} "
              f"critRecall={rows[-1]['critical_recall']:.3f}")

    # ---- safety override on the Random Forest -----------------------------
    # The threshold is tuned on 5-fold OUT-OF-FOLD probabilities of the
    # training set (more stable than a small validation split, no test leak).
    rf = fitted["Random Forest"]
    from sklearn.model_selection import cross_val_predict
    oof = cross_val_predict(rf, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)
    thr, thr_df = tune_threshold(oof, y_train)
    thr_df.to_csv(TABLE_DIR / "critical_threshold_tuning.csv", index=False)
    y_pred_safe = apply_critical_override(rf.predict_proba(X_test), thr)
    rows.append(metrics_row(f"Random Forest + critical override (t={thr})", y_test, y_pred_safe))
    print(f"Critical override threshold = {thr}")

    res = pd.DataFrame(rows)
    res.to_csv(TABLE_DIR / "classification_comparison.csv", index=False)
    print(res.round(3).to_string(index=False))

    with open(TABLE_DIR / "rf_classification_report.txt", "w") as f:
        f.write("Random Forest + critical override - test set\n\n")
        f.write(classification_report(y_test, y_pred_safe, target_names=PRIORITIES, digits=3))
        f.write("\n\nDecision Tree - test set\n\n")
        f.write(classification_report(y_test, fitted["Decision Tree"].predict(X_test),
                                      target_names=PRIORITIES, digits=3))

    # ---- figures ------------------------------------------------------------
    plot_confusion(y_test, fitted["Decision Tree"].predict(X_test), "Decision Tree", "cm_decision_tree.png")
    plot_confusion(y_test, rf.predict(X_test), "Random Forest", "cm_random_forest.png")
    plot_confusion(y_test, y_pred_safe, f"Random Forest + critical override (t={thr})", "cm_rf_override.png")
    plot_model_comparison(res)
    plot_feature_importance(rf, X_test, y_test)
    plot_decision_tree(fitted["Decision Tree"])
    plot_threshold(thr_df, thr)

    # ---- save the production model bundle -------------------------------------
    bundle = {
        "pipeline": rf,
        "decision_tree": fitted["Decision Tree"],
        "features": FEATURES,
        "classes": PRIORITIES,
        "critical_threshold": thr,
        "feature_medians": X_train.median(numeric_only=True).to_dict(),
        "test_metrics": res.iloc[-1].to_dict(),
        "rf_params": grid.best_params_,
    }
    joblib.dump(bundle, MODEL_PATH, compress=3)
    with open(TABLE_DIR / "learning_summary.json", "w") as f:
        json.dump({k: v for k, v in bundle.items()
                   if k in ("critical_threshold", "test_metrics", "rf_params")}, f, indent=2, default=float)
    print(f"Saved model -> {MODEL_PATH}")


# --------------------------------------------------------------------------
# Plot helpers
# --------------------------------------------------------------------------
def plot_confusion(y_true, y_pred, title, fname):
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    cm = confusion_matrix(y_true, y_pred, labels=range(4))
    ConfusionMatrixDisplay(cm, display_labels=PRIORITIES).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Predicted priority")
    ax.set_ylabel("True priority")
    fig.tight_layout()
    fig.savefig(FIG_DIR / fname, dpi=160)
    plt.close(fig)


def plot_model_comparison(res: pd.DataFrame):
    metrics = ["accuracy", "macro_f1", "critical_recall"]
    labels = ["Accuracy", "Macro F1", "Critical recall"]
    sub = res.copy()
    sub["model"] = sub["model"].str.replace(r" \(t=.*\)", "", regex=True).str.replace(
        "Random Forest + critical override", "RF + override")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    w = 0.26
    x = np.arange(len(sub))
    colors = ["#3B6FB6", "#7FA7D9", "#C8233C"]
    for i, (m, lab) in enumerate(zip(metrics, labels)):
        bars = ax.bar(x + (i - 1) * w, sub[m], w, label=lab, color=colors[i])
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.2f}",
                    ha="center", fontsize=7.5)
    ax.set_xticks(x, sub["model"], fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score (test set)")
    ax.set_title("Triage classifiers - test-set comparison")
    ax.legend(loc="lower right", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "model_comparison.png", dpi=160)
    plt.close(fig)


def plot_feature_importance(rf, X_test, y_test):
    imp = rf.named_steps["model"].feature_importances_
    perm = permutation_importance(rf, X_test, y_test, n_repeats=8, random_state=SEED,
                                  scoring="f1_macro", n_jobs=-1)
    df = pd.DataFrame({"feature": FEATURES, "gini_importance": imp,
                       "permutation_importance": perm.importances_mean})
    df = df.sort_values("gini_importance", ascending=True)
    df.to_csv(TABLE_DIR / "feature_importance.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), sharey=True)
    axes[0].barh(df["feature"], df["gini_importance"], color="#3B6FB6")
    axes[0].set_title("Random Forest - Gini importance")
    axes[1].barh(df["feature"], df["permutation_importance"], color="#E8743B")
    axes[1].set_title("Permutation importance (drop in macro F1)")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_importance.png", dpi=160)
    plt.close(fig)


def plot_decision_tree(dt):
    fig, ax = plt.subplots(figsize=(22, 10))
    plot_tree(dt.named_steps["model"], max_depth=3, feature_names=FEATURES,
              class_names=PRIORITIES, filled=True, rounded=True, fontsize=9, ax=ax,
              impurity=False, proportion=True)
    ax.set_title("Decision Tree (top 4 levels shown)", fontsize=16)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "decision_tree.png", dpi=130)
    plt.close(fig)


def plot_threshold(df, thr):
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.plot(df["threshold"], df["critical_recall"], "-o", ms=3, label="Critical recall", color="#C8233C")
    ax.plot(df["threshold"], df["critical_precision"], "-o", ms=3, label="Critical precision", color="#3B6FB6")
    ax.axvline(thr, ls="--", color="grey")
    ax.text(thr + 0.01, 0.05, f"chosen t={thr}", fontsize=9)
    ax.set_xlabel("P(Critical) override threshold")
    ax.set_ylabel("Validation score")
    ax.set_title("Safety trade-off for the Critical class")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "critical_threshold.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
