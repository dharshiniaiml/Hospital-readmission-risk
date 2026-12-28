# Hospital readmission risk

Estimates which patients with diabetes may return to hospital within 30 days, so staff can decide who to call first. It also checks whether the model works equally well for different groups of patients.

**Not a medical device.** This is a student project using US records from 1999 to 2008.

![Demo](reports/demo.png)

## Results

Tested on 19,802 hospital stays from patients the model never saw. 11.2% of them led to a return within 30 days.

| Model | ROC AUC (95% range) | Returns caught when flagging about 20% | Flagged patients who returned |
|---|---|---|---|
| Logistic regression | 0.658 (0.646 to 0.672) | 37.3% | 20.7% |
| **Gradient boosting** | **0.663 (0.652 to 0.676)** | **38.1%** | **20.9%** |

Calling the flagged patients would reach nearly twice as many returning patients as calling the same number at random. The model still misses about 6 in 10, so it can support a nurse's judgement but not replace it.

The predicted risks are close to what happened:

![Calibration](reports/calibration.png)

## Fairness check

Race and gender are not inputs. Results are still compared by group, because a model can still treat groups differently.

| Group | Returns caught | ROC AUC |
|---|---|---|
| Women | 39.9% | 0.668 |
| Men | 36.1% | 0.658 |
| African American | 36.6% | 0.649 |
| Caucasian | 38.8% | 0.662 |
| Under 40 | 53.1% | 0.765 |
| 80 and over | 38.3% | 0.627 |

The largest gap is by age: the model separates risk less well for patients over 80. Groups with fewer than 50 returns are left out because their results would be unreliable.

## Design choices

- **Split by patient.** Some patients appear many times. All stays of one patient stay on the same side of the split.
- **Removed impossible cases.** Patients who died or went to hospice are excluded.
- **Accuracy is not reported.** Predicting "no return" for everyone would score about 89% and help nobody.
- **Threshold set by capacity.** It assumes a hospital can call 20% of patients.

## Run it

Needs Python 3.13.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Retrain with `python train.py`, which downloads the data. Run tests with `pytest`.

## Limitations

- US hospitals from 1999 to 2008 differ from Indian hospitals today. It would need local data and clinical testing.
- The data has no information on home support, income or whether medicines were taken.
- The explanations show patterns, not causes.

## Data

Diabetes 130-US Hospitals, UCI Machine Learning Repository. Strack et al., *BioMed Research International*, 2014. It is downloaded from a public copy and not stored here.
