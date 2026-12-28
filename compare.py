"""Comparison with the base study, shown in the clinical mode.

As in ETKAN_final_PartsA-L.ipynb (Part B.3), both models are trained on the base study's 952 training patients
with the base study's own preprocessing (age bins, one-hot encoding, standard scaling, K-Modes cluster label):
  - ET-KAN with the configuration selected by cross-validation (w = 0.6, tau = 0.4);
  - the base study's stacking model (Ashraf et al., 2026, Scientific Reports): random forest (300 trees)
    + Extra Trees (550 trees) + decision tree (depth 7) -> logistic regression, threshold 0.5.
Built by build_base_paper_model.py. If base_paper_model.pkl (or .pkl.gz) is missing, the app runs without the comparison.
"""
import os
import gzip
import numpy as np
import pandas as pd
import cloudpickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PATH = os.environ.get("BASE_PAPER_MODEL") or next(
    (f for f in ["base_paper_model.pkl.gz", "base_paper_model.pkl"] if os.path.exists(f)), "base_paper_model.pkl")
AVAILABLE = os.path.exists(PATH)
PAPER = "the base study's stacking model (Ashraf et al., 2026)"
SHORT = "Base study: stacking (Ashraf et al., 2026)"
THRESHOLD = 0.5                       # the base study's decision threshold


def load(path=PATH):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as f:
        return cloudpickle.load(f)


def predict(b, age, sex, chest_pain, resting_bp, cholesterol, fbs, rest_ecg, max_hr, ex_angina, oldpeak, st_slope):
    """Risk of ET-KAN and of the base study's stacking model (both as in the thesis comparison) for one patient."""
    age = min(max(float(age), 28.0), 77.0)                       # the base study's age bins cover 28-77
    age_bin = int(pd.cut([age], bins=[27, 39, 49, 59, 69, 77], labels=[0, 1, 2, 3, 4], include_lowest=True)[0])
    r = {"sex": int(sex), "resting bp s": float(resting_bp), "cholesterol": float(cholesterol),
         "fasting blood sugar": int(fbs), "max heart rate": float(max_hr), "exercise angina": int(ex_angina),
         "oldpeak": float(oldpeak), "age_bin": age_bin,
         "chest pain type_2": int(chest_pain) == 2, "chest pain type_3": int(chest_pain) == 3,
         "chest pain type_4": int(chest_pain) == 4, "resting ecg_1": int(rest_ecg) == 1,
         "resting ecg_2": int(rest_ecg) == 2, "ST slope_1": int(st_slope) == 1, "ST slope_2": int(st_slope) == 2,
         "ST slope_3": int(st_slope) == 3}
    x = pd.DataFrame([r], columns=b["km_columns"]).astype(float)
    x[b["num"]] = b["scaler"].transform(x[b["num"]])
    x.insert(0, "clusters", b["kmodes"].predict(x))
    x = x[b["columns"]]
    p_base = float(b["stack"].predict_proba(x)[0, 1])
    z = x.astype(np.float32).values
    c = b["cfg"]
    p_etkan = float(c["w"] * b["et"].predict_proba(z)[0, 1] + (1 - c["w"]) * b["kan"].predict_proba(z)[0, 1])
    return p_etkan, p_base


def chart(p_etkan, tau, p_base):
    rows = [(SHORT, p_base, THRESHOLD), ("ET-KAN (proposed)", p_etkan, tau)]
    fig, ax = plt.subplots(figsize=(7.2, 2.2))
    for i, (n, p, t) in enumerate(rows):
        ax.barh(i, p, color="#d62728" if p >= t else "#2ca02c", height=0.55)
        ax.plot([t, t], [i - 0.38, i + 0.38], color="black", lw=1.6)
        ax.text(p + 0.02, i, f"{p:.0%}", va="center", fontsize=9)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlim(0, 1.1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Heart disease risk (black line = threshold; red = disease predicted)", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def summary(p_etkan, tau, p_base):
    a, b = p_etkan >= tau, p_base >= THRESHOLD
    verdict = lambda x: "heart disease" if x else "no heart disease"
    if a == b:
        return True, f"Both models predict **{verdict(a)}**."
    return False, (f"The models disagree: ET-KAN predicts **{verdict(a)}**, "
                   f"the base study's model predicts **{verdict(b)}**.")


def benchmark_table(b):
    m = b["benchmark"]
    fmt = lambda k, v: f"{v:.4f}" if k in ("MCC", "AUC") else f"{v:.2%}"
    return pd.DataFrame({"Metric": list(m["ET-KAN"]),
                         "ET-KAN": [fmt(k, v) for k, v in m["ET-KAN"].items()],
                         "Base study": [fmt(k, v) for k, v in m["Base study (stacking)"].items()]})


BENCH_TITLE = "Test results on the base study's 238 test patients"
BENCH_NOTE = ("Same data, preprocessing, train/test split and seeds as the base study (mean over seeds 0, 7, 123 and 2024). "
              "ET-KAN classified 227 of the 238 patients correctly and missed 4 sick patients, against 8 for the base study.")
ABOUT = ("**Base study** (Ashraf et al., 2026, *Scientific Reports*): a stacking ensemble of a random forest (300 trees), "
         "Extra Trees (550 trees) and a decision tree (depth 7), combined by logistic regression, with the authors' own "
         "preprocessing. It was trained here with the authors' code on their 952 training patients and reproduces their "
         "published results. It uses the same 11 attributes as ET-KAN and a threshold of 0.5.\n\n"
         "**ET-KAN in this comparison** is trained exactly like the base study (same 952 patients, same preprocessing), "
         "as in the thesis. The result at the top of the page uses the interface model, which was also trained on "
         "extra patients to cover a wider age range, so its percentage can differ slightly.")
