# CarePriority

An AI-based decision support **prototype** for intensive care. It monitors vital signs and blood tests, forecasts the next 6 hours, raises alarms, and asks a nurse to review each concern before a doctor is informed.

> **Not a medical device.** This is a research prototype. Never use it for real care decisions.

![Overview with alarms, insights and patient cards](figures/overview.png)

## Demo

**[Try the live demo](https://anumbme.github.io/carepriority-demo/)**, or open [`docs/index.html`](docs/index.html) in a browser. It works offline, all patients in it are made up, and nothing is sent to anyone. Press **Play** to let time run: the condition of some patients changes, and alarms appear.

- **Overview:** key numbers, insights and all patients, with alarms first
- **Patient page:** forecast graph, vital signs, blood tests, history and a list of events
- **Alarms:** pop-up messages for danger values and for high early warnings, with optional sound
- **Escalation:** a nurse confirms the concern, can edit the prepared message, and only then is the doctor informed (simulated)

![Patient page with forecast, blood tests and escalation](figures/patient.png)

## How it works

| Part | Question | Method |
| --- | --- | --- |
| Alarm | Is a vital sign dangerous now? | Fixed limits, no AI |
| Early warning | How likely is a new danger value in the next 6 hours? | Logistic regression |
| Forecast | Where is each vital sign heading, and how sure is that? | Linear regression with an 80 % range |
| Hospital risk | How likely is the patient to die in hospital? | Logistic regression on the first 24 hours |

Every prediction uses only what was known at that moment. Simple models were chosen because their reasons can be shown exactly. The software only suggests; people decide.

Danger limits: heart rate below 40 or above 130, breathing rate below 8 or above 30, oxygen saturation below 90 %, systolic blood pressure below 90 mmHg.

## Results

All results come from hospitals the models had never seen.

### Early warning, next 6 hours

Tested at 5,619 moments in 1,133 patients who had no danger value at that time. A danger value followed in 1,097 cases.

| Method | AUC | 95 % range |
| --- | --- | --- |
| CarePriority warning | 0.695 | 0.68 to 0.71 |
| Simple vital-sign score | 0.686 | 0.67 to 0.70 |

**The model does not rank patients clearly better than the simple score.** What it adds is a chance in percent that can be trusted:

| Level | Moments | Danger value followed | Average predicted chance |
| --- | --- | --- | --- |
| High | 418 | 209 (50%) | 48% |
| Medium | 1,799 | 472 (26%) | 27% |
| Low | 3,402 | 416 (12%) | 12% |

### Forecast, 6 hours ahead

| Vital sign | Average error | Error if nothing changed | Inside the 80 % range |
| --- | --- | --- | --- |
| Heart rate (/min) | 7.55 | 7.83 | 80% |
| Breathing rate (/min) | 2.85 | 3.11 | 80% |
| Oxygen saturation (%) | 1.66 | 1.78 | 80% |
| Systolic blood pressure (mmHg) | 12.7 | 14.42 | 80% |
| Temperature (°C) | 0.35 | 0.39 | 79% |

The forecast is better than assuming no change, but only slightly for most vital signs. Its uncertainty range is reliable.

### Risk of dying in hospital, after 24 hours

Tested on 1,205 patients (117 deaths) from 186 hospitals.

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

- **It misses people.** 416 of the 1,097 danger values followed a low warning, and 40 of the 117 patients who died had been rated low.
- The forecast usually expects values to settle, so it can miss a sudden worsening.
- It was trained on patients who were still in intensive care after 24 hours, not on patients who have already left it.
- Patient history is shown to the staff but not used by the models.
- The data comes from US hospitals in 2014 and 2015. It has not been tested in Germany or anywhere in real use.
- Treatment, consciousness and limits on care are not included, and fairness between patient groups has not been tested.
- The vital-sign score used for comparison is simplified. It is not the full NEWS2 score, which also counts oxygen therapy and consciousness.
- The reasons are patterns in the data, not causes, and some contradict medical knowledge. The hospital risk model counts fever and low bicarbonate as slightly lowering the risk, because it can only learn straight-line effects and these measurements are dangerous in both directions. I left this visible instead of tuning it after seeing the test result.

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

No patient data is stored in this repository. The models were trained on the open, de-identified eICU Collaborative Research Database Demo, available under the Open Database License (ODbL):

> Johnson, A., Pollard, T., Badawi, O., & Raffa, J. (2021). eICU Collaborative Research Database Demo (version 2.0.1). PhysioNet. https://doi.org/10.13026/4mxk-na84

This version was written with AI assistance (Claude).
