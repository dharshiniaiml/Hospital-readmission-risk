# Hospital readmission risk

Estimates which patients with diabetes may return to hospital within 30 days, so staff can decide who to call first. It also checks whether the model works equally well for different groups of patients.

**Not a medical device.** This is a student project using US records from 1999 to 2008.

<a href="https://dharshiniaiml.github.io/Hospital-readmission-risk/"><img src="assets/preview.gif" width="100%" alt="Moving sliders changes a patient's readmission risk. Open the live demo."></a>

<p align="center"><a href="https://dharshiniaiml.github.io/Hospital-readmission-risk/"><img src="assets/open-demo.svg" height="52" alt="Open the live dashboard"></a></p>

## Interactive dashboard

[Open the live demo](https://dharshiniaiml.github.io/Hospital-readmission-risk/) on a phone or computer. Nothing needs installing, and nothing you enter leaves the page.

- **Patient:** move sliders and see the estimate change, with 100 dots showing the risk.
- **What if:** change one factor and compare the results.
- **Follow-up planner:** set how many patients staff can call and see how many returns are caught or missed.
- **Fairness:** compare results by age, gender and race.
- **Records:** see actual return rates for each factor.

The page runs the trained model itself. A test checks that it matches the Python model on 500 random patients.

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

This starts a simpler Python version of the demo. Retrain with `python train.py`, which downloads the data, then run `python export_web.py` to update the dashboard. Run tests with `pytest`.

## Limitations

- US hospitals from 1999 to 2008 differ from Indian hospitals today. It would need local data and clinical testing.
- The data has no information on home support, income or whether medicines were taken.
- The explanations show patterns, not causes.

## Data

Diabetes 130-US Hospitals, UCI Machine Learning Repository. Strack et al., *BioMed Research International*, 2014. It is downloaded from a public copy and not stored here.

## More of my projects

[Blood cell counter](https://github.com/dharshiniaiml/Blood-cell-counter) · [Dengue early warning](https://github.com/dharshiniaiml/Dengue-early-warning) · [MissionReady](https://github.com/dharshiniaiml/MissionReadyconvoyplanner) · [All projects](https://github.com/dharshiniaiml/dharshiniaiml)
