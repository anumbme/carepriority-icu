"""Made-up patients for the demo. No real patient record is used here."""
import numpy as np
import pandas as pd

# story, age, start -> end for each vital sign, then (first, last) blood tests
#                 HR         RR        SpO2      SBP        Temp          lactate     creat.      urea      white     platelets   bicarb.
STORIES = [
    ("After heart surgery, recovering", 61, (92, 80), (18, 16), (96, 98), (108, 122), (36.4, 36.9), (2.1, 1.1), (0.9, 0.8), (17, 15), (11, 10), (165, 172), (23, 25)),
    ("Severe infection, worsening", 78, (104, 128), (22, 31), (95, 91), (112, 84), (38.4, 39.0), (2.8, 6.4), (1.6, 3.1), (38, 61), (17, 24), (140, 82), (20, 14)),
    ("Pneumonia, stable on oxygen", 69, (98, 94), (25, 23), (92, 95), (124, 128), (38.2, 37.6), (1.6, 1.3), (1.0, 1.0), (22, 20), (14, 12), (231, 240), (25, 26)),
    ("Planned surgery, routine stay", 47, (78, 74), (15, 14), (98, 99), (126, 128), (36.6, 36.8), (1.0, 0.9), (0.7, 0.7), (12, 11), (9, 8), (248, 251), (26, 26)),
    ("Kidney failure", 72, (88, 92), (20, 22), (96, 95), (138, 131), (36.7, 36.6), (1.5, 1.9), (4.2, 5.0), (74, 88), (10, 11), (188, 176), (18, 16)),
    ("Bleeding, treated", 55, (118, 88), (22, 17), (97, 98), (88, 118), (36.1, 36.8), (3.9, 1.4), (1.1, 0.9), (34, 26), (12, 10), (121, 134), (19, 24)),
    ("Heart failure", 83, (96, 102), (24, 26), (93, 92), (104, 96), (36.5, 36.4), (1.9, 2.6), (1.8, 2.1), (46, 52), (9, 10), (174, 168), (22, 20)),
    ("Injury after a fall", 34, (94, 82), (17, 16), (98, 98), (118, 124), (36.9, 37.1), (1.8, 1.0), (0.8, 0.8), (13, 12), (13, 11), (219, 226), (24, 26)),
    ("Liver disease with infection", 58, (108, 112), (21, 24), (95, 94), (98, 92), (37.9, 38.1), (3.4, 4.1), (1.9, 2.4), (41, 49), (15, 18), (68, 54), (18, 17)),
    ("Chronic lung disease", 74, (90, 86), (24, 21), (90, 92), (132, 136), (36.8, 36.9), (1.2, 1.0), (0.9, 0.9), (19, 18), (10, 9), (262, 258), (31, 32)),
]
VITAL_NAMES = ("heart_rate", "resp_rate", "spo2", "sbp", "temperature")
LAB_NAMES = ("lactate", "creatinine", "urea_nitrogen", "white_cells", "platelets", "bicarbonate")
NOISE = {"heart_rate": 2.5, "resp_rate": 1.2, "spo2": 0.7, "sbp": 4.0, "temperature": 0.1}


def patients(seed=7):
    """Yield (name, story, age, events) for each made-up patient."""
    rng = np.random.default_rng(seed)
    hours = np.arange(24)
    for number, (story, age, *ranges) in enumerate(STORIES, start=1):
        events = []
        for name, (start, end) in zip(VITAL_NAMES, ranges[:5]):
            values = np.linspace(start, end, 24) + rng.normal(0, NOISE[name], 24)
            if name == "spo2":
                values = values.clip(max=100)
            digits = 1 if name == "temperature" else 0
            events += [(name, int(h), round(float(v), digits)) for h, v in zip(hours, values)]
        for name, (first, last) in zip(LAB_NAMES, ranges[5:]):
            events += [(name, 1, float(first)), (name, 20, float(last))]
        yield f"Demo patient {number:02d}", story, age, pd.DataFrame(events, columns=["name", "hour", "value"])