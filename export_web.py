"""Write docs/model.js, so docs/index.html can run the real model in a browser.

Run after train.py: python export_web.py
Only the trees and group totals are written. No patient records are included.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from readmission.data import CATEGORICAL, FEATURES, GROUPS, NUMERIC, load, split_by_patient
from readmission.model import LABELS, Predictor

OUT = Path(__file__).resolve().parent / "docs" / "model.js"
LIMITS = {"age_years": (5, 95), "time_in_hospital": (1, 14), "num_lab_procedures": (1, 100),
          "num_procedures": (0, 6), "num_medications": (1, 50), "number_outpatient": (0, 15),
          "number_emergency": (0, 12), "number_inpatient": (0, 12), "number_diagnoses": (1, 16)}
BINS = {"age_years": 10, "num_lab_procedures": 10, "num_medications": 5}
CAPACITY = range(5, 61)


def export_trees(booster):
    """Leaf: [value]. Split: [feature, limit, left, right], where a list limit means categories."""
    trees = []
    for (tree,) in booster._predictors:
        rows = []
        for n in tree.nodes:
            if n["is_leaf"]:
                rows.append([round(float(n["value"]), 6)])
                continue
            if n["is_categorical"]:
                bits = int(tree.raw_left_cat_bitsets[n["bitset_idx"]][0])
                limit = [i for i in range(32) if bits >> i & 1]
            else:
                limit = float(n["num_threshold"])
            rows.append([int(n["feature_idx"]), limit, int(n["left"]), int(n["right"])])
        trees.append(rows)
    return trees


def observed_rates(data):
    """Actual return rate for each value of each input. Groups under 200 stays are merged or left out."""
    out = {}
    for name in FEATURES:
        if name in CATEGORICAL:
            key, order = data[name], sorted(data[name].unique())
            text = {k: k for k in order}
        elif name in BINS:
            w = BINS[name]
            key = data[name] // w * w
            order = sorted(key.unique())
            text = {k: f"{int(k)}-{int(k) + w - 1}" for k in order}
        else:
            counts = data[name].value_counts().sort_index()
            rare = [v for v in counts.index if counts[v] < 200 and v > counts.idxmax()]
            top = rare[0] if rare else counts.index[-1]
            if data[name].ge(top).sum() < 200:
                top = counts.index[counts.index.get_loc(top) - 1]
            key = data[name].clip(upper=top)
            order = sorted(key.unique())
            text = {k: f"{int(k)}" + ("+" if k == top and data[name].max() > top else "") for k in order}
        grouped = data.target.groupby(key).agg(["mean", "size"])
        out[name] = [[text[k], round(float(grouped.loc[k, "mean"]), 4), int(grouped.loc[k, "size"])]
                     for k in order if grouped.loc[k, "size"] >= 200]
    return out


def capacity_table(rows, cutoffs):
    y, s = rows.target.values, rows.score.values
    return [[int((s >= c).sum()), int(((s >= c) & (y == 1)).sum())] for c in cutoffs]


def main():
    p, data = Predictor(), load()
    rest, test = split_by_patient(data, 0.2)
    _, valid = split_by_patient(rest, 0.2)
    test = test.assign(score=p.score(test))
    cutoffs = [float(np.quantile(p.score(valid), 1 - c / 100)) for c in CAPACITY]
    groups = {}
    for column in GROUPS:
        groups[column] = [
            {"name": name, "stays": len(rows), "returns": int(rows.target.sum()),
             "auc": round(roc_auc_score(rows.target, rows.score), 3), "table": capacity_table(rows, cutoffs)}
            for name, rows in test.groupby(column) if rows.target.sum() >= 50]
    booster = p.model[-1]
    model = {
        "base": float(booster._baseline_prediction[0, 0]), "trees": export_trees(booster),
        "order": CATEGORICAL + NUMERIC, "labels": LABELS, "options": p.options, "limits": LIMITS,
        "typical": p.typical, "threshold": p.threshold, "average": p.average,
        "percentiles": [round(float(v), 5) for v in np.quantile(test.score, np.linspace(0, 1, 101))],
        "capacity": list(CAPACITY), "test": {"stays": len(test), "returns": int(test.target.sum()),
                                             "table": capacity_table(test, cutoffs)},
        "groups": groups, "observed": observed_rates(data), "records": len(data)}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("window.MODEL = " + json.dumps(model, separators=(",", ":"), default=lambda v: v.item()) + ";\n")
    print(OUT, OUT.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
