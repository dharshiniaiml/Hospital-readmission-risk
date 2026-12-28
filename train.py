"""Train, compare and evaluate. Run: python train.py"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from readmission.data import CATEGORICAL, FEATURES, GROUPS, NUMERIC, load, split_by_patient
from readmission.model import MODEL_PATH, build

FLAG_SHARE = 0.20  # follow-up capacity: the hospital can call 20% of patients


def interval(y, s, rounds=300):
    rng, values = np.random.default_rng(0), []
    for _ in range(rounds):
        i = rng.integers(0, len(y), len(y))
        values.append(roc_auc_score(y[i], s[i]))
    return [round(float(v), 3) for v in np.percentile(values, [2.5, 97.5])]


def main():
    data = load()
    rest, test = split_by_patient(data, 0.2)
    train, valid = split_by_patient(rest, 0.2)
    assert not set(rest.patient_nbr) & set(test.patient_nbr)
    y = test.target.values
    results, fitted = {}, {}
    for kind in ("logistic", "boosting"):
        model = build(kind).fit(train[FEATURES], train.target)
        s = model.predict_proba(test[FEATURES])[:, 1]
        v = model.predict_proba(valid[FEATURES])[:, 1]
        threshold = float(np.quantile(v, 1 - FLAG_SHARE))
        flagged = s >= threshold
        results[kind] = {
            "validation_roc_auc": round(roc_auc_score(valid.target, v), 4),
            "roc_auc": round(roc_auc_score(y, s), 4), "roc_auc_95": interval(y, s),
            "pr_auc": round(average_precision_score(y, s), 4), "brier": round(brier_score_loss(y, s), 4),
            "flagged_share": round(float(flagged.mean()), 4),
            "recall": round(float(flagged[y == 1].mean()), 4),
            "precision": round(float(y[flagged].mean()), 4)}
        fitted[kind] = (model, threshold, s)
    best = max(results, key=lambda k: results[k]["validation_roc_auc"])
    model, threshold, s = fitted[best]
    baseline_flag = test.number_inpatient.values >= 1

    fairness = {}
    for column in GROUPS:
        for name, rows in test.assign(score=s).groupby(column):
            if rows.target.sum() >= 50:
                hit = rows.score >= threshold
                fairness[f"{column}: {name}"] = {
                    "stays": len(rows), "actual_rate": round(rows.target.mean(), 3),
                    "average_score": round(rows.score.mean(), 3), "flagged": round(hit.mean(), 3),
                    "recall": round(hit[rows.target == 1].mean(), 3),
                    "roc_auc": round(roc_auc_score(rows.target, rows.score), 3)}

    typical = {**train[NUMERIC].median().astype(int).to_dict(),
               **{c: train[c].mode()[0] for c in CATEGORICAL}}
    options = {c: sorted(train[c].unique().tolist()) for c in CATEGORICAL}
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "threshold": threshold, "typical": typical, "options": options,
                 "average": float(train.target.mean())}, MODEL_PATH, compress=3)
    report = {"chosen_model": best, "threshold": round(threshold, 4),
              "stays": {"train": len(train), "validation": len(valid), "test": len(test)},
              "test_readmission_rate": round(float(y.mean()), 4), "models": results,
              "simple_rule_any_stay_last_year": {
                  "flagged_share": round(float(baseline_flag.mean()), 4),
                  "recall": round(float(baseline_flag[y == 1].mean()), 4),
                  "precision": round(float(y[baseline_flag].mean()), 4)},
              "by_group": fairness}
    with open("reports/metrics.json", "w") as f:
        json.dump(report, f, indent=2)

    actual, predicted = calibration_curve(y, s, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot([0, .35], [0, .35], "--", color="#999", label="Perfect match")
    ax.plot(predicted, actual, "o-", color="#1f5f8b", label="Model")
    ax.set(xlabel="Predicted risk", ylabel="Actual readmission rate", title="Predicted risk against what happened")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("reports/calibration.png", dpi=150)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
