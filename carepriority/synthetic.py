"""Made-up patients for the demo. No real patient record is used here."""
import numpy as np
import pandas as pd

from .data import VITALS

START, END = 24, 36          # the demo plays these hours
KNOTS = (0, 24, 30, 36)      # hours at which the vital signs below are given
LAB_HOURS = (1, 12, 20, 29)
LAB_ORDER = ("lactate", "creatinine", "urea_nitrogen", "white_cells", "platelets", "bicarbonate")
NOISE = {"heart_rate": 2.0, "resp_rate": 0.9, "spo2": 0.5, "sbp": 3.0, "temperature": 0.08}


def _p(reason, age, sex, conditions, medication, allergies, events, vitals, labs):
    return {"reason": reason, "age": age, "sex": sex, "conditions": conditions, "medication": medication,
            "allergies": allergies, "events": events, "vitals": dict(zip(VITALS, vitals)), "labs": dict(zip(LAB_ORDER, labs))}


# Vital signs in the order heart rate, breathing rate, oxygen, systolic pressure, temperature.
STORIES = [
    _p("Recovery after heart surgery", 61, "Male", ["Coronary artery disease", "High blood pressure"], ["Aspirin", "Bisoprolol", "Atorvastatin"], "None known",
       [(0, "Arrived from the operating room"), (6, "Breathing tube removed")],
       [(92, 80, 79, 78), (18, 16, 16, 15), (96, 98, 98, 98), (108, 122, 124, 125), (36.4, 36.9, 36.9, 36.8)],
       [(2.1, 1.4, 1.1, 0.9), (0.9, 0.9, 0.8, 0.8), (17, 16, 15, 15), (11, 11, 10, 9), (165, 168, 172, 180), (23, 24, 25, 25)]),
    _p("Severe infection (sepsis)", 78, "Female", ["Type 2 diabetes", "Chronic kidney disease"], ["Antibiotics", "Insulin", "Infusions"], "Penicillin",
       [(0, "Admitted from the emergency room"), (2, "Blood cultures taken"), (19, "Lactate rising")],
       [(104, 124, 127, 124), (22, 29, 31, 29), (95, 92, 91, 92), (112, 86, 83, 88), (38.4, 39.0, 38.8, 38.5)],
       [(2.8, 4.1, 6.4, 6.9), (1.6, 2.2, 3.1, 3.4), (38, 47, 61, 66), (17, 21, 24, 25), (140, 112, 82, 71), (20, 17, 14, 13)]),
    _p("Pneumonia", 69, "Male", ["Former smoker", "High blood pressure"], ["Antibiotics", "Oxygen", "Ramipril"], "None known",
       [(0, "Admitted from the ward"), (3, "Chest X-ray: right lower lobe"), (10, "Oxygen reduced")],
       [(98, 94, 104, 112), (25, 23, 28, 32), (93, 95, 91, 87), (124, 128, 124, 120), (38.2, 37.6, 38.1, 38.6)],
       [(1.6, 1.4, 1.3, 2.2), (1.0, 1.0, 1.0, 1.1), (22, 21, 20, 23), (14, 13, 12, 16), (231, 236, 240, 238), (25, 26, 26, 24)]),
    _p("Monitoring after planned surgery", 47, "Female", ["No long-term conditions"], ["Pain relief", "Thrombosis prevention"], "Latex",
       [(0, "Arrived from the operating room"), (8, "First time out of bed")],
       [(78, 74, 73, 72), (15, 14, 14, 14), (98, 99, 99, 99), (126, 128, 127, 126), (36.6, 36.8, 36.7, 36.7)],
       [(1.0, 0.9, 0.9, 0.8), (0.7, 0.7, 0.7, 0.7), (12, 11, 11, 11), (9, 9, 8, 8), (248, 250, 251, 254), (26, 26, 26, 26)]),
    _p("Acute kidney failure", 72, "Male", ["Chronic kidney disease", "Gout", "High blood pressure"], ["Amlodipine", "Infusions"], "Contrast agent",
       [(0, "Admitted from the ward"), (14, "Kidney specialist informed")],
       [(88, 92, 93, 94), (20, 22, 22, 23), (96, 95, 95, 94), (138, 131, 129, 126), (36.7, 36.6, 36.6, 36.6)],
       [(1.5, 1.7, 1.9, 2.0), (4.2, 4.7, 5.0, 5.3), (74, 81, 88, 93), (10, 10, 11, 11), (188, 182, 176, 174), (18, 17, 16, 15)]),
    _p("Stomach bleeding, treated", 55, "Male", ["Stomach ulcer", "Back pain"], ["Acid blocker", "Blood transfusion"], "None known",
       [(0, "Admitted from the emergency room"), (2, "Bleeding stopped by endoscopy"), (4, "Two units of blood given")],
       [(118, 88, 108, 136), (22, 17, 21, 26), (97, 98, 97, 95), (94, 118, 101, 78), (36.1, 36.8, 36.6, 36.3)],
       [(3.9, 2.0, 1.4, 3.6), (1.1, 1.0, 0.9, 1.1), (34, 30, 26, 37), (12, 11, 10, 13), (121, 130, 134, 112), (19, 23, 24, 20)]),
    _p("Heart failure", 83, "Female", ["Heart failure", "Atrial fibrillation"], ["Furosemide", "Apixaban", "Bisoprolol"], "None known",
       [(0, "Admitted from the ward"), (5, "Echocardiogram done")],
       [(96, 102, 104, 103), (24, 26, 27, 26), (93, 92, 92, 92), (104, 97, 95, 96), (36.5, 36.4, 36.4, 36.4)],
       [(1.9, 2.2, 2.6, 2.7), (1.8, 1.9, 2.1, 2.1), (46, 49, 52, 53), (9, 9, 10, 10), (174, 171, 168, 167), (22, 21, 20, 20)]),
    _p("Injury after a fall", 34, "Male", ["No long-term conditions"], ["Pain relief"], "None known",
       [(0, "Admitted from the emergency room"), (1, "CT scan: broken ribs"), (9, "Second CT scan: no change")],
       [(94, 82, 80, 78), (17, 16, 16, 15), (98, 98, 98, 99), (118, 124, 125, 126), (36.9, 37.1, 37.0, 36.9)],
       [(1.8, 1.2, 1.0, 0.9), (0.8, 0.8, 0.8, 0.8), (13, 12, 12, 12), (13, 12, 11, 10), (219, 222, 226, 230), (24, 25, 26, 26)]),
    _p("Liver disease with infection", 58, "Female", ["Liver cirrhosis", "Type 2 diabetes"], ["Antibiotics", "Albumin", "Spironolactone"], "Sulfonamides",
       [(0, "Admitted from the ward"), (4, "Abdominal fluid tested")],
       [(108, 112, 109, 104), (21, 24, 23, 22), (95, 94, 95, 95), (103, 97, 101, 106), (37.9, 38.1, 37.8, 37.5)],
       [(3.4, 3.9, 4.1, 3.2), (1.9, 2.2, 2.4, 2.2), (41, 45, 49, 47), (15, 17, 18, 16), (68, 61, 54, 56), (18, 17, 17, 19)]),
    _p("Worsening chronic lung disease", 74, "Female", ["COPD", "Osteoporosis"], ["Inhalers", "Cortisone", "Oxygen"], "None known",
       [(0, "Admitted from the emergency room"), (1, "Breathing support by mask started"), (16, "Mask support reduced")],
       [(90, 86, 85, 84), (24, 21, 20, 20), (91, 93, 93, 93), (132, 136, 135, 134), (36.8, 36.9, 36.8, 36.8)],
       [(1.2, 1.1, 1.0, 1.0), (0.9, 0.9, 0.9, 0.9), (19, 19, 18, 18), (10, 10, 9, 9), (262, 260, 258, 260), (31, 32, 32, 32)]),
]


def patients(seed=7):
    """Yield (name, story, events); events hold the vital signs and blood tests of 36 hours."""
    rng, hours = np.random.default_rng(seed), np.arange(END)
    for number, story in enumerate(STORIES, start=1):
        rows = []
        for name in VITALS:
            values = np.interp(hours, KNOTS, story["vitals"][name]) + rng.normal(0, NOISE[name], len(hours))
            values = values.clip(max=100) if name == "spo2" else values
            rows += [(name, int(h), round(float(v), 1 if name == "temperature" else 0)) for h, v in zip(hours, values)]
        for name in LAB_ORDER:
            rows += [(name, h, float(v)) for h, v in zip(LAB_HOURS, story["labs"][name])]
        events = pd.DataFrame(rows, columns=["name", "hour", "value"])
        yield f"Demo patient {number:02d}", story, events.assign(known_hour=events["hour"])
