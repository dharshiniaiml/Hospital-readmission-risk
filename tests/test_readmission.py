import pandas as pd
import pytest

from readmission.data import FEATURES, GROUPS, diagnosis_group, split_by_patient
from readmission.model import Predictor


@pytest.fixture(scope="module")
def predictor():
    return Predictor()


@pytest.mark.parametrize("code,group", [("250.83", "Diabetes"), ("428", "Circulatory"), ("486", "Respiratory"),
                                        ("459.8", "Circulatory"), ("V57", "Other"), ("?", "Other")])
def test_diagnosis_groups(code, group):
    assert diagnosis_group(code) == group


def test_patient_never_in_both_sets():
    frame = pd.DataFrame({"patient_nbr": [i // 3 for i in range(300)]})
    a, b = split_by_patient(frame, 0.2)
    assert not set(a.patient_nbr) & set(b.patient_nbr)


def test_race_and_gender_are_not_inputs():
    assert not set(GROUPS) & set(FEATURES)


def test_past_stays_raise_the_risk(predictor):
    low = predictor.predict({**predictor.typical, "number_inpatient": 0})
    high = predictor.predict({**predictor.typical, "number_inpatient": 5})
    assert 0 < low["risk"] < high["risk"] < 1
    assert high["shifts"][0][0] == "Hospital stays last year"


def test_missing_value_is_reported(predictor):
    with pytest.raises(ValueError, match="age_years"):
        predictor.predict({k: v for k, v in predictor.typical.items() if k != "age_years"})
