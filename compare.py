"""Comparison mode: ET-KAN vs CardioTransfer-X (Ughakpoteni et al., 2026, J. Cardiovasc. Transl. Res.).

The paper's model is XGBoost pre-trained on the Hungary, Switzerland and VA Long Beach patients and fine-tuned on
the Cleveland patients, trained here with the authors' code and settings (their run 42). It needs two attributes
that ET-KAN does not use: the number of major vessels coloured by fluoroscopy (ca) and the thallium stress test
result (thal). "ET-KAN (same data as the paper)" is ET-KAN trained on exactly the paper's patients and attributes,
the version compared with the paper in ETKAN_vs_CardioTransferX_Ughakpoteni2026_Cleveland.ipynb.
"""
import os
import numpy as np
import pandas as pd
import cloudpickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PATH = os.environ.get("CARDIOTRANSFERX_MODEL", "cardiotransferx_model.pkl")
try:
    import xgboost as xgb
    AVAILABLE = os.path.exists(PATH)
except ImportError:                      # xgboost missing: the app runs without the comparison mode
    AVAILABLE = False

PAPER = "Ughakpoteni et al. (2026), Journal of Cardiovascular Translational Research"
CA = [("0 vessels", 0), ("1 vessel", 1), ("2 vessels", 2), ("3 vessels", 3)]
THAL = [("Normal", 1), ("Fixed defect", 2), ("Reversible defect", 3)]
CA_LABEL = "Major vessels coloured by fluoroscopy (0–3)"
THAL_LABEL = "Thallium stress test result"


def load(path=PATH):
    with open(path, "rb") as f:
        b = cloudpickle.load(f)
    clf = xgb.XGBClassifier()
    clf.load_model(bytearray(b["xgb_json"]))
    b["xgb"] = clf
    return b


def paper_row(b, age, sex, chest_pain, resting_bp, max_hr, ex_angina, oldpeak, st_slope, ca, thal):
    """The interface's coding -> the paper's coding (chest pain 1-4 -> 0-3, ST slope 1-3 -> 0-2)."""
    r = {"sex": int(sex), "age": float(age), "ca": int(ca), "thalach": float(max_hr), "cp": int(chest_pain) - 1,
         "exang": int(ex_angina), "trestbps": float(resting_bp), "thal": int(thal), "slope": int(st_slope) - 1,
         "oldpeak": float(oldpeak)}
    return pd.DataFrame([r], columns=b["feats"])


def predict(b, age, sex, chest_pain, resting_bp, max_hr, ex_angina, oldpeak, st_slope, ca, thal):
    """Risk of CardioTransfer-X and of ET-KAN trained on the same data, for one patient."""
    x = paper_row(b, age, sex, chest_pain, resting_bp, max_hr, ex_angina, oldpeak, st_slope, ca, thal)
    p_paper = float(b["xgb"].predict_proba(x)[0, 1])
    e = b["etkan_same_data"]
    p_same = float(e["w"] * e["et"].predict_proba(x)[0, 1] + (1 - e["w"]) * e["kan"].predict_proba(x)[0, 1])
    return p_paper, p_same


def results_table(rows):
    """rows: list of (model, risk, threshold, attributes used)."""
    return pd.DataFrame([{"Model": m, "Heart disease risk": f"{p:.1%}", "Threshold": f"{t:.2f}",
                          "Prediction": "Heart disease" if p >= t else "No heart disease", "Attributes used": a}
                         for m, p, t, a in rows])


def chart(rows):
    fig, ax = plt.subplots(figsize=(7.2, 0.9 + 0.75 * len(rows)))
    names = [r[0] for r in rows][::-1]
    risks = [r[1] for r in rows][::-1]
    thrs = [r[2] for r in rows][::-1]
    colors = ["#d62728" if p >= t else "#2ca02c" for p, t in zip(risks, thrs)]
    ax.barh(names, risks, color=colors, height=0.55)
    for i, (p, t) in enumerate(zip(risks, thrs)):
        ax.plot([t, t], [i - 0.38, i + 0.38], color="black", lw=1.6)
        ax.text(p + 0.02, i, f"{p:.0%}", va="center", fontsize=9)
    ax.set_xlim(0, 1.1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Heart disease risk (black line = threshold; red = disease predicted)", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def benchmark_table(b):
    """Mean test performance over 30 splits of the paper's protocol (from the comparison notebook)."""
    m = b["benchmark"]
    return pd.DataFrame({"Metric": list(m["ET-KAN"]),
                         "ET-KAN (same data)": [f"{v:.1%}" if k != "AUC" else f"{v:.3f}" for k, v in m["ET-KAN"].items()],
                         "CardioTransfer-X (paper)": [f"{v:.1%}" if k != "AUC" else f"{v:.3f}" for k, v in m["CardioTransfer-X"].items()]})


ABOUT = ("**Paper's model (CardioTransfer-X):** XGBoost pre-trained on 615 patients from Hungary, Switzerland and "
         "VA Long Beach, then fine-tuned on 242 Cleveland patients, with the authors' code and settings. "
         "It uses 10 attributes, including two that ET-KAN does not need (major vessels and thallium test).\n\n"
         "**ET-KAN (same data as the paper):** ET-KAN trained on exactly the same patients and attributes, "
         "for a fair comparison.\n\n"
         "**Your ET-KAN (thesis model):** the model of the clinical mode, trained on 1,190 patients with 11 attributes.")

BENCH_NOTE = ("Mean test results over 30 different splits of the paper's protocol (31 Cleveland test patients each). "
              "ET-KAN had a significantly higher accuracy (Wilcoxon p = 0.038) and AUC (p = 0.043); "
              "CardioTransfer-X found more sick patients (higher recall) but raised more false alarms (lower specificity).")
