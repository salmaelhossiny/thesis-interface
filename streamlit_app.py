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

KEYS = ["age", "sex", "cp", "bp", "chol", "fbs", "ecg", "hr", "ang", "op", "sl"]
DEFAULTS = [54, 1, 4, 130.0, 240.0, 0, 0, 140.0, 0, 1.0, 2]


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


# ---------- default / example values ----------
for k, v in zip(KEYS, DEFAULTS):
    st.session_state.setdefault(k, v)

EXAMPLES = B.get("examples", [])


def load_example():
    choice = st.session_state["example_choice"]
    if choice == 0:
        return
    ex = EXAMPLES[choice - 1]
    for k, v in zip(KEYS, ex):
        st.session_state[k] = float(v) if k in ("bp", "chol", "hr", "op") else int(v)


def pick(label, options, key):
    values = [v for _, v in options]
    names = {v: n for n, v in options}
    if st.session_state[key] not in values:
        st.session_state[key] = values[0]
    return st.selectbox(label, values, format_func=lambda v: names[v], key=key)


# ---------- page ----------
st.title("ET-KAN: heart disease risk prediction")
st.markdown("Hybrid of **Extra Trees** and a **Kolmogorov–Arnold Network**, trained on the 952 training "
            "patients of the 1,190-patient Statlog + Cleveland + Hungary dataset with the base paper's "
            "preprocessing. Enter a patient's data and press **Predict**.")

if EXAMPLES:
    st.selectbox("Load an example patient from the test set", list(range(len(EXAMPLES) + 1)),
                 format_func=lambda i: "— choose —" if i == 0 else f"Example patient {i}",
                 key="example_choice", on_change=load_example)

c1, c2 = st.columns(2)
with c1:
    age = st.slider("Age (years)", 28, 77, key="age", step=1)
    sex = pick("Sex", SEX, "sex")
    cp = pick("Chest pain type", CHEST_PAIN, "cp")
    bp = st.number_input("Resting blood pressure (mm Hg)", 0.0, 220.0, key="bp")
    chol = st.number_input("Serum cholesterol (mg/dl); 0 = not measured, as in the dataset", 0.0, 650.0, key="chol")
    fbs = pick("Fasting blood sugar > 120 mg/dl", YES_NO, "fbs")
with c2:
    ecg = pick("Resting ECG", REST_ECG, "ecg")
    hr = st.number_input("Maximum heart rate achieved", 60.0, 210.0, key="hr")
    ang = pick("Exercise-induced angina", YES_NO, "ang")
    op = st.number_input("Oldpeak (ST depression)", -3.0, 7.0, step=0.1, key="op")
    sl = pick("ST slope (peak exercise)", ST_SLOPE, "sl")

if st.button("Predict", type="primary"):
    p, p_et, p_kan, tbl = predict(age, sex, cp, bp, chol, fbs, ecg, hr, ang, op, sl)
    positive = p >= CFG["tau"]

    st.divider()
    r1, r2 = st.columns([1, 2])
    with r1:
        st.metric("Heart disease risk", f"{p:.1%}")
        st.progress(min(max(p, 0.0), 1.0))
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
