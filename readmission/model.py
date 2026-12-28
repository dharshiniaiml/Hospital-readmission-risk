"""Models and the predictor used by the demo."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from .data import CATEGORICAL, FEATURES, NUMERIC

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.joblib"
LABELS = {
    "age_years": "Age", "time_in_hospital": "Days in hospital", "num_lab_procedures": "Lab tests",
    "num_procedures": "Procedures", "num_medications": "Medicines given",
    "number_outpatient": "Outpatient visits last year", "number_emergency": "Emergency visits last year",
    "number_inpatient": "Hospital stays last year", "number_diagnoses": "Recorded conditions",
    "admission": "Admission type", "discharge": "Discharged to", "main_diagnosis": "Main diagnosis",
    "hba1c": "HbA1c result", "insulin": "Insulin", "medicine_changed": "Diabetes medicine changed",
}


def build(kind):
    if kind == "logistic":
        prep = make_column_transformer(
            (make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                           StandardScaler()), NUMERIC),
            (OneHotEncoder(handle_unknown="ignore"), CATEGORICAL))
        return make_pipeline(prep, LogisticRegression(max_iter=2000, C=0.5))
    prep = make_column_transformer(
        (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL),
        remainder="passthrough")
    return make_pipeline(prep, HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=250, max_leaf_nodes=15, min_samples_leaf=100,
        l2_regularization=1.0, categorical_features=list(range(len(CATEGORICAL))), random_state=42))


class Predictor:
    def __init__(self, path=MODEL_PATH):
        saved = joblib.load(path)
        self.model, self.threshold = saved["model"], saved["threshold"]
        self.typical, self.options, self.average = saved["typical"], saved["options"], saved["average"]

    def score(self, rows):
        return self.model.predict_proba(pd.DataFrame(rows)[FEATURES])[:, 1]

    def predict(self, patient: dict) -> dict:
        """Score one stay and show how each value shifts the score from a typical stay's value."""
        missing = [f for f in FEATURES if f not in patient]
        if missing:
            raise ValueError("Missing: " + ", ".join(missing))
        rows = [patient] + [{**patient, f: self.typical[f]} for f in FEATURES]
        scores = self.score(rows)
        shifts = [(LABELS[f], patient[f], float(scores[0] - s)) for f, s in zip(FEATURES, scores[1:])]
        shifts.sort(key=lambda item: -abs(item[2]))
        return {"risk": float(scores[0]), "flag": bool(scores[0] >= self.threshold),
                "shifts": [s for s in shifts if abs(s[2]) >= 0.002][:6]}
