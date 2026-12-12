# CarePriority

An AI-based decision support **prototype** that helps staff decide which intensive care patients to review first. It estimates each patient's risk after 24 hours, shows the reasons, and asks a nurse to confirm before a doctor is notified.

> **Not a medical device.** This is a research prototype. Never use it for real care decisions.

## Demo

Open [`docs/index.html`](docs/index.html) in a browser. It works offline, all patients in it are made up, and the doctor notification is only simulated.

## How it works

1. **Input:** age, vital signs and blood tests from the first 24 hours in intensive care. Nothing recorded later is used.
2. **Model:** a logistic regression with 14 inputs estimates the risk of dying in hospital. It was chosen because every score can be explained exactly.
3. **Ranking:** high (from 25 %), medium (from 10 %) or low. These limits are fixed, so a level can also be empty.
4. **Person in charge:** the software only suggests an order. A nurse confirms or rejects each concern.

## Results

Trained and tested on 1,205 patients (117 deaths) from 186 hospitals. Each test used only hospitals the model had never seen.

![AUC of the model compared with two simpler methods](figures/auc.png)

| Method | AUC in unseen hospitals | 95 % range |
| --- | --- | --- |
| **CarePriority model** | **0.78** | 0.74 to 0.82 |
| Simple vital-sign score | 0.70 | 0.66 to 0.75 |
| Age only | 0.67 | 0.62 to 0.71 |

An AUC of 0.5 is guessing and 1.0 is perfect. With randomly shuffled outcomes the model scores 0.50, so the test itself does not create a result.

| Level | Patients | Died | Average predicted risk |
| --- | --- | --- | --- |
| High | 81 | 32 (40 %) | 41 % |
| Medium | 302 | 45 (15 %) | 15 % |
| Low | 822 | 40 (5 %) | 5 % |

All numbers are in [`results.json`](results.json).

## Limitations

- **It misses people.** 40 of the 117 patients who died had been rated low.
- It predicts death in hospital, which is not the same as needing help soon. Half of the deaths came more than 89 hours after the prediction.
- It covers patients who are still in intensive care after 24 hours, not patients who have already left it.
- The data comes from US hospitals in 2014 and 2015. It has not been tested in Germany or anywhere in real use.
- Treatment, consciousness and limits on care are not included, and fairness between patient groups has not been tested.
- The vital-sign score used for comparison is simplified. It is not the full NEWS2 score, which also counts oxygen therapy and consciousness.
- The reasons are patterns in the data, not causes, and some contradict medical knowledge. The model counts fever and low bicarbonate as slightly lowering the risk, because it can only learn straight-line effects and these measurements are dangerous in both directions. I left this visible instead of tuning it after seeing the test result.

## What I learned

An earlier prototype used the MIMIC-III demo and looked excellent (AUC 0.92). Checking it showed why: it used the last readings before death, typically about one hour earlier. With only the first 24 hours, a model trained on that demo was no better than guessing. All 100 patients in it died at some point, so it cannot show what separates survivors.

That is why this version has a fixed time limit, a larger dataset, and automatic tests that fail if later information gets in.

## Run it yourself

```
python -m pip install -r requirements.txt
python -m carepriority dashboard
python -m pytest
```

To repeat the training, download `patient`, `lab`, `vitalPeriodic`, `vitalAperiodic` and `nurseCharting` (`.csv.gz`) from the [eICU demo](https://physionet.org/content/eicu-crd-demo/2.0.1/) into one folder, then run:

```
python -m carepriority evaluate path/to/folder
```

## Data and credits

No patient data is stored in this repository. The model was trained on the open, de-identified eICU Collaborative Research Database Demo, available under the Open Database License (ODbL):

> Johnson, A., Pollard, T., Badawi, O., & Raffa, J. (2021). eICU Collaborative Research Database Demo (version 2.0.1). PhysioNet. https://doi.org/10.13026/4mxk-na84

This version was written with AI assistance (Claude).
