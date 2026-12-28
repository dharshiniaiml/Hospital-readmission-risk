"""Download, clean and split hospital stays."""
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

DATA = Path(__file__).resolve().parent.parent / "data" / "diabetic_data.csv"
SOURCE = ("https://raw.githubusercontent.com/fairlearn/talks/main/"
          "2021_scipy_tutorial/data/diabetic_data.csv")
# Discharge codes for death or hospice care: these patients can't be, or aren't
# expected to be, readmitted, so including them would distort the model.
EXCLUDED_DISCHARGES = {11, 13, 14, 19, 20, 21}

NUMERIC = ["age_years", "time_in_hospital", "num_lab_procedures", "num_procedures",
           "num_medications", "number_outpatient", "number_emergency", "number_inpatient",
           "number_diagnoses"]
CATEGORICAL = ["admission", "discharge", "main_diagnosis", "hba1c", "insulin", "medicine_changed"]
FEATURES = NUMERIC + CATEGORICAL
GROUPS = ["race", "gender", "age_band"]  # used only to check fairness, never as separate inputs


def diagnosis_group(code) -> str:
    """Group ICD-9 codes into broad body systems."""
    text = str(code)
    if text.startswith("250"):
        return "Diabetes"
    try:
        n = float(text)
    except ValueError:
        return "Other"
    ranges = [("Circulatory", 390, 459), ("Respiratory", 460, 519), ("Digestive", 520, 579),
              ("Genitourinary", 580, 629), ("Musculoskeletal", 710, 739),
              ("Injury", 800, 999), ("Cancer", 140, 239)]
    single = {785: "Circulatory", 786: "Respiratory", 787: "Digestive", 788: "Genitourinary"}
    if int(n) in single:
        return single[int(n)]
    return next((name for name, low, high in ranges if low <= n < high + 1), "Other")


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw[~raw.discharge_disposition_id.isin(EXCLUDED_DISCHARGES)].copy()
    low_age = raw.age.str.extract(r"\[(\d+)-")[0].astype(int)
    out = raw[["patient_nbr", "race", "gender"] + [c for c in NUMERIC if c != "age_years"]].copy()
    out["age_years"] = low_age + 5
    out["age_band"] = np.select([low_age < 40, low_age < 60, low_age < 80],
                                ["Under 40", "40-59", "60-79"], "80 and over")
    out["admission"] = raw.admission_type_id.map({1: "Emergency", 2: "Urgent", 3: "Planned"}).fillna("Unknown")
    out["discharge"] = raw.discharge_disposition_id.map(
        {1: "Home", 6: "Home with care", 8: "Home with care", 3: "Nursing facility",
         22: "Rehabilitation"}).fillna("Other")
    out["main_diagnosis"] = raw.diag_1.map(diagnosis_group)
    out["hba1c"] = raw.A1Cresult.fillna("Not tested").replace(
        {"None": "Not tested", "Norm": "Normal", ">7": "Above 7%", ">8": "Above 8%"})
    out["insulin"] = raw.insulin
    out["medicine_changed"] = raw.change.map({"Ch": "Yes", "No": "No"})
    out["race"] = out.race.replace("?", "Unknown").fillna("Unknown")
    out["target"] = (raw.readmitted == "<30").astype(int)
    return out.reset_index(drop=True)


def load() -> pd.DataFrame:
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        print("Downloading hospital data")
        urllib.request.urlretrieve(SOURCE, DATA)
    return clean(pd.read_csv(DATA, low_memory=False))


def split_by_patient(frame, size, seed=42):
    """Keep every stay of one patient on the same side of the split."""
    a, b = next(GroupShuffleSplit(1, test_size=size, random_state=seed)
                .split(frame, groups=frame.patient_nbr))
    return frame.iloc[a], frame.iloc[b]
