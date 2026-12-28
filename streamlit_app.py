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
import screening as SCR
import compare as CMP                          # comparison with Ughakpoteni et al. (2026)

st.set_page_config(page_title="ET-KAN heart disease risk", layout="wide")

# The age-extended model (Part K of the notebook) is used when its file is present; otherwise the research model.
BUNDLE_PATH = os.environ.get("ETKAN_MODEL") or next(
    (f for f in ["etkan_model_age_extended.pkl", "etkan_model.pkl"] if os.path.exists(f)), "etkan_model.pkl")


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


CHEST_PAIN = [("Typical angina", 1),
              ("Atypical angina", 2),
              ("Non-anginal pain", 3),
              ("Asymptomatic", 4)]
REST_ECG = [("Normal", 0),
            ("ST-T wave abnormality", 1),
            ("Left ventricular hypertrophy", 2)]
ST_SLOPE = [("Upsloping", 1), ("Flat", 2), ("Downsloping", 3)]
YES_NO = [("No", 0), ("Yes", 1)]
SEX = [("Female", 0), ("Male", 1)]

AGE_MIN, AGE_MAX = B.get("age_range", (28, 77))   # ages of the training patients (20–80 for the age-extended model)

KEYS = ["age", "sex", "cp", "bp", "chol", "fbs", "ecg", "hr", "ang", "op", "sl"]
DEFAULTS = [54, None, None, 130.0, 240.0, None, None, 140.0, None, 1.0, None]   # None = option not chosen yet
REQUIRED = {"sex": "Sex", "cp": "Chest pain type", "fbs": "Fasting blood sugar", "ecg": "Resting ECG",
            "ang": "Exercise-induced angina", "sl": "ST slope"}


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
    return p, p_et, p_kan, tbl, row.iloc[0].to_dict(), z



# ---------- age extrapolation outside the training ages (28–77) ----------
# The model was trained on patients aged 28–77. For other ages it predicts at the nearest training age and the
# risk is then shifted by the age effect estimated from the 952 training patients: a logistic regression of
# heart disease on all 11 attributes gives beta = 0.0244 per year of age (odds x1.28 per 10 years,
# 95 % CI 1.01–1.69). All test patients are aged 28–77, so this never changes any reported result.
AGE_BETA = 0.0244   # per year: age effect in the paper's 952 training patients (Part J), used for ages outside the
                    # model's range with either model file (the India data shows no age effect, Part I)
AGE_OR10 = round(float(np.exp(10 * AGE_BETA)), 2)


def age_extrapolate(p, tbl, age, model_age):
    """Shift the risk on the log-odds scale for ages outside 28–77; unchanged inside."""
    if age == model_age:
        return p, tbl
    shift = AGE_BETA * (age - model_age)
    q = min(max(p, 1e-6), 1 - 1e-6)
    p_adj = 1 / (1 + np.exp(-(np.log(q / (1 - q)) + shift)))
    t = tbl.copy()
    t.loc[t["Feature"] == "age", "Contribution to log-odds"] = (
        t.loc[t["Feature"] == "age", "Contribution to log-odds"] + shift).round(3)
    t = t.sort_values("Contribution to log-odds", key=np.abs, ascending=False).reset_index(drop=True)
    t["Effect"] = np.where(t["Contribution to log-odds"] > 0, "raises risk vs average patient", "lowers risk vs average patient")
    return float(p_adj), t


# ---------- reliability checks, confidence score and explanation ----------
NUM_LABELS = {"resting bp s": ("Resting blood pressure", "mm Hg"), "cholesterol": ("Cholesterol", "mg/dl"),
              "max heart rate": ("Maximum heart rate", "bpm"), "oldpeak": ("Oldpeak", "mm")}


def reliability_checks(entered_age, model_age, values, z):
    """Checks that lower the reliability of a prediction.
    Returns a list of (warning shown to the user, confidence factor, reason shown under the confidence score).
    The factors come from the thesis notebook: H.4 (cholesterol not recorded: 88 % vs 97 % accuracy) and
    H.9 (unusual patients: 75 % vs 96 % accuracy). Age is checked first."""
    out = []
    if model_age != entered_age:
        years = AGE_MIN - entered_age if entered_age < AGE_MIN else entered_age - AGE_MAX
        child = (" Coronary heart disease is very rare in children and adolescents, and this model is meant for adults."
                 if entered_age < 18 else "")
        out.append((f"The model was trained on patients aged {AGE_MIN}–{AGE_MAX}. For an age of {entered_age:g}, the risk "
                    f"was extrapolated from age {model_age:g} using the age effect measured in the paper's patients "
                    f"(odds ×{AGE_OR10} per 10 years), so the estimate is less reliable.{child}",
                    max(0.3, 1 - 0.02 * years),
                    f"The age ({entered_age:g}) is {years:g} years outside the ages the model learned from "
                    f"({AGE_MIN}–{AGE_MAX}); the risk was extrapolated from age {model_age:g}. The further outside "
                    f"the range, the lower the confidence."))
    if values["cholesterol"] == 0:
        out.append(("Cholesterol was not recorded (0). In testing, the model was less accurate for such patients "
                    "(88 % vs 97 %), so treat this estimate with more caution.", 0.91,
                    "Cholesterol was not recorded; in testing, accuracy for such patients was 88 % instead of 97 %."))
    A = B.get("applicability")
    if A:
        for c, (name, unit) in NUM_LABELS.items():
            v = values[c]
            if c in ("cholesterol", "resting bp s") and v == 0:
                continue                                       # 0 = not measured
            lo, hi = A["ranges"][c]
            if v < lo or v > hi:
                out.append((f"{name} {v:g} {unit} is outside the range seen in training ({lo:g}–{hi:g} {unit}), "
                            f"so this estimate is less reliable.", 0.85,
                            f"{name} ({v:g} {unit}) is outside the range of the training patients ({lo:g}–{hi:g} {unit})."))
        d = float(A["nn"].kneighbors(z, n_neighbors=A["k"])[0].mean())
        if d > A["distance_threshold"]:
            out.append(("This patient's combination of values is unusual compared with the training patients. "
                        "In testing, predictions for such patients were less accurate (75 % vs 96 %).", 0.78,
                        "The combination of values is unusual compared with the training patients; in testing, "
                        "accuracy for such patients was 75 % instead of 96 %."))
    return out


def confidence_score(p, checks):
    """Confidence indicator (0–100): the model's own certainty, lowered by every reliability check that applies."""
    tau = CFG["tau"]
    certainty = (p - tau) / (1 - tau) if p >= tau else (tau - p) / tau   # 0 at the threshold, 1 at 0 % or 100 %
    score = 50 + 50 * certainty
    if certainty >= 0.6:
        reasons = [f"The predicted risk ({p:.0%}) is far from the decision threshold ({tau:.0%}), "
                   f"so the model is clearly on one side."]
    elif certainty >= 0.3:
        reasons = [f"The predicted risk ({p:.0%}) is moderately far from the decision threshold ({tau:.0%})."]
    else:
        reasons = [f"The predicted risk ({p:.0%}) is close to the decision threshold ({tau:.0%}), so a small change "
                   f"in the values could change the prediction."]
    for _, factor, _ in checks:
        score *= factor
    score = int(round(min(100, max(0, score))))
    level = "High" if score >= 80 else "Medium" if score >= 60 else "Low"
    return score, level, reasons


def describe(feature, v):
    """Readable name, the patient's value, and (if the value is a known risk factor) a short medical note."""
    names = {"chest pain type": dict((b, a.split(" | ")[0]) for a, b in CHEST_PAIN), "resting ecg": dict((b, a.split(" | ")[0]) for a, b in REST_ECG),
             "ST slope": {0: "Unknown", **dict((b, a.split(" | ")[0]) for a, b in ST_SLOPE)}}
    if feature == "ST slope":
        return ("ST slope", names["ST slope"].get(int(v["ST slope"]), "?"),
                "a flat or downsloping ST segment during exercise is a sign that the heart muscle receives too "
                "little blood (ischaemia)" if v["ST slope"] in (2, 3) else None)
    if feature == "chest pain type":
        return ("Chest pain type", names["chest pain type"][int(v["chest pain type"])],
                "in the training data, patients with asymptomatic chest pain were the group most often diagnosed "
                "with heart disease, because coronary disease is often silent" if v["chest pain type"] == 4 else None)
    if feature == "sex":
        return ("Sex", "Male" if v["sex"] == 1 else "Female",
                "men have a higher risk of coronary heart disease than women of the same age" if v["sex"] == 1 else None)
    if feature == "exercise angina":
        return ("Exercise-induced angina", "Yes" if v["exercise angina"] == 1 else "No",
                "chest pain during exercise is a typical sign of narrowed coronary arteries"
                if v["exercise angina"] == 1 else None)
    if feature == "oldpeak":
        return ("Oldpeak (ST depression)", f"{v['oldpeak']:g} mm",
                "ST depression during exercise indicates reduced blood flow to the heart" if v["oldpeak"] >= 1 else None)
    if feature == "max heart rate":
        return ("Maximum heart rate", f"{v['max heart rate']:g} bpm",
                "a low maximum heart rate during exercise points to reduced exercise capacity, which is linked to "
                "heart disease" if v["max heart rate"] <= 130 else None)
    if feature == "cholesterol":
        if v["cholesterol"] == 0:
            return ("Cholesterol", "not recorded",
                    "in the training data, most patients without a recorded cholesterol value had heart disease")
        return ("Cholesterol", f"{v['cholesterol']:g} mg/dl",
                "high cholesterol contributes to plaque in the arteries" if v["cholesterol"] >= 240 else None)
    if feature == "resting bp s":
        return ("Resting blood pressure", f"{v['resting bp s']:g} mm Hg",
                "high blood pressure strains the heart and the arteries" if v["resting bp s"] >= 140 else None)
    if feature == "fasting blood sugar":
        return ("Fasting blood sugar > 120 mg/dl", "Yes" if v["fasting blood sugar"] == 1 else "No",
                "high fasting blood sugar (diabetes) is a major risk factor" if v["fasting blood sugar"] == 1 else None)
    if feature == "resting ecg":
        return ("Resting ECG", names["resting ecg"][int(v["resting ecg"])],
                "the resting ECG shows signs of strain or earlier damage" if v["resting ecg"] in (1, 2) else None)
    if feature == "age":
        return ("Age", f"{v['age']:g} years", "the risk of heart disease rises with age" if v["age"] >= 55 else None)
    if feature == "patient cluster (K-Modes)":
        return ("Patient profile", "similar to higher-risk patients",
                "the patient's overall combination of values resembles the group of training patients (found by "
                "K-Modes clustering) in which heart disease was more common")
    return (feature, "", None)


def main_factor(tbl, values):
    """The attribute that raised the risk the most (KAN part), as (name, value, share of the risk-raising effect)."""
    pos = tbl[tbl["Contribution to log-odds"] > 0]
    if pos.empty:
        return None
    name, value, _ = describe(pos.iloc[0]["Feature"], values)
    return name, value, pos.iloc[0]["Contribution to log-odds"] / pos["Contribution to log-odds"].sum()


def details_markdown(p, positive, checks, tbl, values):
    """Markdown shown under the result: confidence score, then (if heart disease is predicted) the explanation."""
    score, level, reasons = confidence_score(p, checks)
    md = [f"#### Confidence: {score} / 100 ({level})"]
    md += [f"- {r}" for r in reasons]
    if positive:
        pos = tbl[tbl["Contribution to log-odds"] > 0]
        neg = tbl[tbl["Contribution to log-odds"] < 0]
        md.append("\n#### Why heart disease was predicted")
        if pos.empty:
            md.append("No single attribute raised the risk above that of an average patient; the prediction comes "
                      "from the combination of attributes, which the Extra Trees part of the model captures.")
        else:
            total = pos["Contribution to log-odds"].sum()
            f0 = pos.iloc[0]
            name, value, note = describe(f0["Feature"], values)
            md.append(f"The attribute that contributed **most** is **{name}: {value}**, which accounts for "
                      f"{f0['Contribution to log-odds'] / total:.0%} of the factors that raised the risk"
                      + (f": {note}." if note else ", compared with an average patient."))
            if len(pos) > 1:
                md.append("\nOther attributes that raised the risk:")
                for _, r in pos.iloc[1:4].iterrows():
                    n, val, nt = describe(r["Feature"], values)
                    md.append(f"- **{n}: {val}** ({r['Contribution to log-odds'] / total:.0%})" + (f": {nt}." if nt else "."))
            if not neg.empty:
                low = [f"{describe(f, values)[0]} ({describe(f, values)[1]})" for f in neg["Feature"].iloc[:2]]
                md.append("\nAttributes that lowered the risk: " + ", ".join(low) + ".")
    return "\n".join(md)


def contribution_chart(tbl, title="Why? KAN feature contributions compared with an average patient"):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    t = tbl.iloc[::-1]
    ax.barh(t["Feature"], t["Contribution to log-odds"],
            color=["#d62728" if v > 0 else "#1f77b4" for v in t["Contribution to log-odds"]])
    ax.axvline(0, color="k", lw=0.7)
    ax.set_xlabel("contribution to log-odds (red raises risk, blue lowers it)")
    ax.set_title(title)
    fig.tight_layout()
    return fig


# ---------- default / example values ----------
for k, v in zip(KEYS, DEFAULTS):
    st.session_state.setdefault(k, v)

def pick(label, options, key):
    """Drop-down menu that starts empty (nothing chosen) until the user picks an option."""
    values = [v for _, v in options]
    names = {v: n for n, v in options}
    if st.session_state.get(key) not in values:
        st.session_state[key] = None
    return st.selectbox(label, values, index=None, format_func=lambda v: names[v], key=key,
                        placeholder="Choose an option")


# ---------- page ----------
st.title("ET-KAN: heart disease risk prediction")
st.markdown("Hybrid of **Extra Trees** and a **Kolmogorov–Arnold Network**. "
            "Choose a mode, enter the data and press **Predict** to estimate the heart disease risk.")
CLINICAL, SCREENING = "Clinical mode: I have exercise stress test results", "Screening mode: no medical tests (age, smoking, BMI, health questions)"
COMPARE = "Comparison mode: ET-KAN vs the paper's model (Ughakpoteni et al., 2026)"
MODES = [CLINICAL] + ([SCREENING] if SCR.AVAILABLE else []) + ([COMPARE] if CMP.AVAILABLE else [])
MODE = st.radio("Mode", MODES, key="mode")


def clinical_page():

    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input("Age (years)", min_value=1, max_value=150, key="age", step=1)
        sex = pick("Sex :red[*]", SEX, "sex")
        cp = pick("Chest pain type (asymptomatic = no chest pain) :red[*]", CHEST_PAIN, "cp")
        bp = st.number_input("Resting blood pressure (mm Hg)", 0.0, 300.0, key="bp")
        chol = st.number_input("Serum cholesterol (mg/dl), below 200 is normal; enter 0 if not measured", 0.0, 1000.0, key="chol")
        fbs = pick("Fasting blood sugar > 120 mg/dl :red[*]", YES_NO, "fbs")
    with c2:
        ecg = pick("Resting ECG :red[*]", REST_ECG, "ecg")
        hr = st.number_input("Maximum heart rate achieved (bpm), normal from 60 to 202", 30.0, 250.0, key="hr")
        ang = pick("Exercise-induced angina :red[*]", YES_NO, "ang")
        op = st.number_input("Oldpeak (ST depression during exercise vs. rest, mm): 0 = none, 0.5 = mild, 2+ = marked; 1 mm or more is abnormal", -5.0, 10.0, step=0.1, key="op")
        sl = pick("ST slope (shape of the ST segment on the ECG during exercise) :red[*]", ST_SLOPE, "sl")
    st.caption(":red[*] Required field")

    predict_clicked = st.button("Predict", type="primary")
    missing = [name for key, name in REQUIRED.items() if st.session_state.get(key) is None]
    if predict_clicked and missing:
        st.error("Please fill in all required fields (marked *). Missing: " + ", ".join(missing) + ".")
    elif predict_clicked:
        model_age = min(max(age, AGE_MIN), AGE_MAX)
        p_model, p_et, p_kan, tbl, values, z = predict(model_age, sex, cp, bp, chol, fbs, ecg, hr, ang, op, sl)
        p, tbl = age_extrapolate(p_model, tbl, age, model_age)          # only changes ages outside 28–77
        positive = p >= CFG["tau"]
        checks = reliability_checks(age, model_age, values, z)
        values = {**values, "age": float(age)}                             # the explanation shows the entered age

        st.divider()
        # 1. the verdict first
        if positive:
            mf = main_factor(tbl, values)
            st.error("### Heart disease predicted" + (
                f"\n**Main contributing factor: {mf[0]}: {mf[1]}** ({mf[2]:.0%} of the factors that raised the risk)"
                if mf else ""))
        else:
            st.success("### No heart disease predicted")
        # 2. the percentage
        r1, r2 = st.columns([1, 2])
        with r1:
            st.metric("Heart disease risk", f"{p:.1%}")
            st.progress(min(max(p, 0.0), 1.0))
        with r2:
            st.markdown(f"- ET-KAN risk probability: **{p:.1%}** (decision threshold τ = {CFG['tau']})\n"
                        f"- Extra Trees part: {p_et:.1%} | KAN part: {p_kan:.1%} | fusion weight w = {CFG['w']}")
        # 3. the confidence score and, for heart disease, the explanation
        st.markdown(details_markdown(p, positive, checks, tbl, values), unsafe_allow_html=True)

        e1, e2 = st.columns(2)
        with e1:
            st.pyplot(contribution_chart(tbl))
        with e2:
            st.markdown("**Feature contributions (KAN)**")
            st.dataframe(tbl, hide_index=True, width="stretch")


def screening_page():
    S = load_screening()
    st.markdown("For adults without test results. The model was trained on the answers of 286,130 US adults "
                "(CDC BRFSS 2022 survey).")
    for k, _, _ in SCR.QUESTIONS:
        st.session_state.setdefault("s_" + k, None)
    st.session_state.setdefault("s_age", 50)
    st.session_state.setdefault("s_h", 170.0)
    st.session_state.setdefault("s_w", 75.0)
    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input("Age (years)", min_value=1, max_value=150, step=1, key="s_age")
        h = st.number_input("Height (cm)", 100.0, 230.0, key="s_h")
        wkg = st.number_input("Weight (kg)", 25.0, 300.0, key="s_w")
        bmi = SCR.bmi_from(h, wkg)
        st.caption(f"Body mass index (BMI): **{bmi:.1f} kg/m²** (18.5–24.9 is normal)")
    for col, qs in ((c1, SCR.QUESTIONS[:3]), (c2, SCR.QUESTIONS[3:])):
        with col:
            for k, q, opts in qs:
                pick(q + " :red[*]", opts, "s_" + k)
    st.caption(":red[*] Required field")
    if st.button("Predict", type="primary", key="s_predict"):
        missing = [SCR.REQUIRED[k] for k, _, _ in SCR.QUESTIONS if st.session_state.get("s_" + k) is None]
        if missing:
            st.error("Please fill in all required fields (marked *). Missing: " + ", ".join(missing) + ".")
            return
        answers = {k: st.session_state["s_" + k] for k, _, _ in SCR.QUESTIONS}
        p, p_et, p_kan, tbl, values = SCR.predict(S, age, bmi, answers)
        tau = S["cfg"]["tau"]
        positive = p >= tau
        st.divider()
        if positive:
            mf = SCR.main_factor(tbl)
            st.error("### High risk of heart disease" + (
                f"\n**Main contributing factor: {mf[1]}: {SCR.describe(mf[0], values)[0]}** "
                f"({mf[2]:.0%} of the factors that raised the risk)" if mf else ""))
        else:
            st.success("### Low risk of heart disease")
        r1, r2 = st.columns([1, 2])
        with r1:
            st.metric("Heart disease risk", f"{p:.1%}")
            st.progress(min(max(p, 0.0), 1.0))
        with r2:
            st.markdown(f"- ET-KAN risk probability: **{p:.1%}** (decision threshold τ = {tau}; "
                        f"average adult in the survey: {S['prevalence']:.1%})\n"
                        f"- Extra Trees part: {p_et:.1%} | KAN part: {p_kan:.1%} | fusion weight w = {S['cfg']['w']}")
        st.markdown(SCR.details_markdown(S, p, positive, tbl, values))
        e1, e2 = st.columns(2)
        with e1:
            st.pyplot(contribution_chart(tbl, "Why? KAN contributions compared with an average adult"))
        with e2:
            st.markdown("**Answer contributions (KAN)**")
            st.dataframe(tbl.drop(columns="key"), hide_index=True, width="stretch")


@st.cache_resource
def load_screening():
    return SCR.load()


@st.cache_resource
def load_compare():
    return CMP.load()


def comparison_page():
    C = load_compare()
    st.markdown(f"Compare the prediction of **ET-KAN** with the model of **{CMP.PAPER}** for the same patient.")
    defaults = {"c_age": 54, "c_bp": 130.0, "c_chol": 240.0, "c_hr": 140.0, "c_op": 1.0}
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)
    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input("Age (years)", min_value=1, max_value=150, key="c_age", step=1)
        sex = pick("Sex :red[*]", SEX, "c_sex")
        cp = pick("Chest pain type (asymptomatic = no chest pain) :red[*]", CHEST_PAIN, "c_cp")
        bp = st.number_input("Resting blood pressure (mm Hg)", 0.0, 300.0, key="c_bp")
        chol = st.number_input("Serum cholesterol (mg/dl); enter 0 if not measured", 0.0, 1000.0, key="c_chol")
        fbs = pick("Fasting blood sugar > 120 mg/dl :red[*]", YES_NO, "c_fbs")
        ca = pick(CMP.CA_LABEL + " :red[*]", CMP.CA, "c_ca")
    with c2:
        ecg = pick("Resting ECG :red[*]", REST_ECG, "c_ecg")
        hr = st.number_input("Maximum heart rate achieved (bpm)", 30.0, 250.0, key="c_hr")
        ang = pick("Exercise-induced angina :red[*]", YES_NO, "c_ang")
        op = st.number_input("Oldpeak (ST depression during exercise vs. rest, mm)", -5.0, 10.0, step=0.1, key="c_op")
        sl = pick("ST slope :red[*]", ST_SLOPE, "c_sl")
        thal = pick(CMP.THAL_LABEL + " :red[*]", CMP.THAL, "c_thal")
    st.caption(":red[*] Required field. The last two attributes are needed only by the paper's model.")
    if st.button("Compare", type="primary", key="c_predict"):
        req = {"c_sex": "Sex", "c_cp": "Chest pain type", "c_fbs": "Fasting blood sugar", "c_ecg": "Resting ECG",
               "c_ang": "Exercise-induced angina", "c_sl": "ST slope", "c_ca": "Major vessels", "c_thal": "Thallium test"}
        missing = [n for k, n in req.items() if st.session_state.get(k) is None]
        if missing:
            st.error("Please fill in all required fields (marked *). Missing: " + ", ".join(missing) + ".")
            return
        model_age = min(max(age, AGE_MIN), AGE_MAX)
        p_model, _, _, tbl, _, _ = predict(model_age, sex, cp, bp, chol, fbs, ecg, hr, ang, op, sl)
        p_thesis, _ = age_extrapolate(p_model, tbl, age, model_age)
        p_paper, p_same = CMP.predict(C, age, sex, cp, bp, hr, ang, op, sl, ca, thal)
        rows = [("Your ET-KAN (thesis model)", p_thesis, CFG["tau"], "11 clinical attributes"),
                ("ET-KAN (same data as the paper)", p_same, C["etkan_same_data"]["tau"], "the paper's 10 attributes"),
                ("CardioTransfer-X (paper's model)", p_paper, C["xgb_threshold"], "the paper's 10 attributes")]
        st.divider()
        r1, r2 = st.columns([3, 2])
        with r1:
            st.pyplot(CMP.chart(rows))
        with r2:
            st.dataframe(CMP.results_table(rows)[["Model", "Heart disease risk", "Prediction"]], hide_index=True, width="stretch")
        agree = len({p >= t for _, p, t, _ in rows}) == 1
        (st.success if agree else st.warning)("All three models agree." if agree else "The models disagree for this patient.")
        st.markdown("#### Test performance on the paper's own data")
        st.dataframe(CMP.benchmark_table(C), hide_index=True, width="stretch")
        st.caption(CMP.BENCH_NOTE)
        with st.expander("About the models"):
            st.markdown(CMP.ABOUT)


if MODE == CLINICAL:
    clinical_page()
elif MODE == COMPARE:
    comparison_page()
else:
    screening_page()
