"""ET-KAN heart-disease risk interface (Streamlit).
Loads the trained model saved by Part G of the thesis notebook (etkan_model.pkl).
Run locally with:  streamlit run streamlit_app.py"""
import os
import numpy as np
import pandas as pd
import cloudpickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="ET-KAN heart disease risk", layout="wide")

BUNDLE_PATH = os.environ.get("ETKAN_MODEL", "etkan_model.pkl")


@st.cache_resource
def load_bundle(path):
    with open(path, "rb") as f:
        return cloudpickle.load(f)


B = load_bundle(BUNDLE_PATH)
PP, MODEL, CFG = B["pp"], B["model"], B["cfg"]
FEATURE_NAMES, RAW_COLS = B["feature_names"], B["raw_columns"]


# Readable names for the model's internal columns (dummy columns are grouped back to their original feature)
def raw_group(col):
    if col == "clusters":
        return "patient cluster (K-Modes)"
    if col == "age_bin":
        return "age"
    for base in ["chest pain type", "resting ecg", "ST slope"]:
        if col.startswith(base):
            return base
    return col


CHEST_PAIN = [("Typical angina", 1), ("Atypical angina", 2), ("Non-anginal pain", 3), ("Asymptomatic", 4)]
REST_ECG = [("Normal", 0), ("ST-T wave abnormality", 1), ("Left ventricular hypertrophy", 2)]
ST_SLOPE = [("Upsloping", 1), ("Flat", 2), ("Downsloping", 3)]
YES_NO = [("No", 0), ("Yes", 1)]
SEX = [("Female", 0), ("Male", 1)]

AGE_MIN, AGE_MAX = 28, 77   # age range of the training patients



def predict(age, sex, chest_pain, resting_bp, cholesterol, fbs, rest_ecg, max_hr, ex_angina, oldpeak, st_slope):
    row = pd.DataFrame([{
        "age": float(age), "sex": int(sex), "chest pain type": int(chest_pain), "resting bp s": float(resting_bp),
        "cholesterol": float(cholesterol), "fasting blood sugar": int(fbs), "resting ecg": int(rest_ecg),
        "max heart rate": float(max_hr), "exercise angina": int(ex_angina), "oldpeak": float(oldpeak),
        "ST slope": int(st_slope)}], columns=RAW_COLS)
    z = PP.transform(row)                                   # the authors' preprocessing (fitted on training data)
    p_et = float(MODEL.et.predict_proba(z)[0, 1])
    p_kan = float(MODEL.kan.predict_proba(z)[0, 1])
    p = CFG["w"] * p_et + (1 - CFG["w"]) * p_kan            # ET-KAN soft voting

    # KAN explanation: each feature's additive contribution to the log-odds
    contrib = {}
    for i, col in enumerate(FEATURE_NAMES):
        g = raw_group(col)
        contrib[g] = contrib.get(g, 0.0) + float(MODEL.kan.edge_function(i, z[:, i])[0]) - B["kan_baseline"][i]
    tbl = (pd.DataFrame({"Feature": list(contrib), "Contribution to log-odds": list(contrib.values())})
           .sort_values("Contribution to log-odds", key=np.abs, ascending=False).reset_index(drop=True))
    tbl["Effect"] = np.where(tbl["Contribution to log-odds"] > 0,
                             "raises risk vs average patient", "lowers risk vs average patient")
    tbl["Contribution to log-odds"] = tbl["Contribution to log-odds"].round(3)
    return p, p_et, p_kan, tbl


def contribution_chart(tbl):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    t = tbl.iloc[::-1]
    ax.barh(t["Feature"], t["Contribution to log-odds"],
            color=["#d62728" if v > 0 else "#1f77b4" for v in t["Contribution to log-odds"]])
    ax.axvline(0, color="k", lw=0.7)
    ax.set_xlabel("contribution to log-odds (red raises risk, blue lowers it)")
    ax.set_title("Why? KAN feature contributions compared with an average patient")
    fig.tight_layout()
    return fig


# ---------- input helpers: every field starts empty and is required ----------
def pick(label, options, key):
    values = [v for _, v in options]
    names = {v: n for n, v in options}
    return st.selectbox(f"{label} *", values, index=None, placeholder="Select...",
                        format_func=lambda v: names[v], key=key)


def num(label, key, min_value=None, max_value=None, step=1.0, fmt=None):
    return st.number_input(f"{label} *", min_value=min_value, max_value=max_value, value=None,
                           step=step, format=fmt, placeholder="Enter a value", key=key)


# ---------- page ----------
st.title("ET-KAN: heart disease risk prediction")
st.markdown("Hybrid of **Extra Trees** and a **Kolmogorov–Arnold Network**. "
            "Enter a patient's data and press **Predict** to estimate their heart disease risk.")
st.caption("Fields marked * are required.")

c1, c2 = st.columns(2)
with c1:
    age = num("Age (years)", "age", min_value=0, step=1, fmt="%d")
    sex = pick("Sex", SEX, "sex")
    cp = pick("Chest pain type", CHEST_PAIN, "cp")
    bp = num("Resting blood pressure (mm Hg)", "bp", 0.0, 300.0)
    chol = num("Serum cholesterol (mg/dl); enter 0 if not measured", "chol", 0.0, 1000.0)
    fbs = pick("Fasting blood sugar > 120 mg/dl", YES_NO, "fbs")
with c2:
    ecg = pick("Resting ECG", REST_ECG, "ecg")
    hr = num("Maximum heart rate achieved (bpm)", "hr", 30.0, 250.0)
    ang = pick("Exercise-induced angina", YES_NO, "ang")
    op = num("Oldpeak (ST depression, mm)", "op", -5.0, 10.0, step=0.1)
    sl = pick("ST slope (peak exercise)", ST_SLOPE, "sl")

FIELDS = {"Age": age, "Sex": sex, "Chest pain type": cp, "Resting blood pressure": bp,
          "Serum cholesterol": chol, "Fasting blood sugar": fbs, "Resting ECG": ecg,
          "Maximum heart rate": hr, "Exercise-induced angina": ang, "Oldpeak": op, "ST slope": sl}

if st.button("Predict", type="primary"):
    missing = [name for name, v in FIELDS.items() if v is None]
    if missing:
        st.error("Please fill in all required fields (*). Missing: " + ", ".join(missing))
        st.stop()
    age = int(age)
    model_age = min(max(age, AGE_MIN), AGE_MAX)
    p, p_et, p_kan, tbl = predict(model_age, sex, cp, bp, chol, fbs, ecg, hr, ang, op, sl)
    positive = p >= CFG["tau"]

    st.divider()
    r1, r2 = st.columns([1, 2])
    with r1:
        st.metric("Heart disease risk", f"{p:.1%}")
        st.progress(min(max(p, 0.0), 1.0))
        if model_age != age:
            st.warning(f"The model was trained on patients aged {AGE_MIN}–{AGE_MAX}. An age of {age} is outside "
                       f"that range, so it was treated as {model_age} for this prediction; the estimate is less reliable.")
    with r2:
        if positive:
            st.error("### Heart disease predicted")
        else:
            st.success("### No heart disease predicted")
        st.markdown(f"- ET-KAN risk probability: **{p:.1%}** (decision threshold τ = {CFG['tau']})\n"
                    f"- Extra Trees part: {p_et:.1%} | KAN part: {p_kan:.1%} | fusion weight w = {CFG['w']}")

    e1, e2 = st.columns(2)
    with e1:
        st.pyplot(contribution_chart(tbl))
    with e2:
        st.markdown("**Feature contributions (KAN)**")
        st.dataframe(tbl, hide_index=True, width="stretch")

st.caption("Research prototype for a bachelor thesis. Not a medical device and not medical advice.")
