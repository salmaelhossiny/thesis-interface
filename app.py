"""ET-KAN heart-disease risk interface (Gradio), styled like the Streamlit version.
Loads the trained model saved by Part G of the thesis notebook (etkan_model.pkl).
Works as a standalone app (python app.py / Hugging Face Spaces)."""
import os
import numpy as np
import pandas as pd
import cloudpickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr
import screening as SCR
import compare as CMP                          # comparison with Ughakpoteni et al. (2026)

# ZeroGPU Spaces require at least one @spaces.GPU function; this placeholder is never called,
# so every prediction runs on CPU and uses no GPU quota. Ignored when `spaces` is not installed.
try:
    import spaces

    @spaces.GPU(duration=1)
    def _zerogpu_placeholder():
        pass
except ImportError:
    pass

# The age-extended model (Part K of the notebook) is used when its file is present; otherwise the research model.
BUNDLE_PATH = os.environ.get("ETKAN_MODEL") or next(
    (f for f in ["etkan_model_age_extended.pkl", "etkan_model.pkl"] if os.path.exists(f)), "etkan_model.pkl")
with open(BUNDLE_PATH, "rb") as f:
    B = cloudpickle.load(f)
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
DISCLAIMER = "Research prototype for a bachelor thesis."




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


def result_html(p, p_et, p_kan, positive, checks, mf=None, extrap=None):
    """Verdict first, then the percentage and progress bar, no limitation messages."""
    pct = f"{p:.1%}"
    bar = max(0.0, min(1.0, p)) * 100
    if positive:
        sub = (f"<div class='ek-sub'>Main contributing factor: <b>{mf[0]}: {mf[1]}</b> "
               f"({mf[2]:.0%} of the factors that raised the risk)</div>" if mf else "")
        box = f"<div class='ek-box ek-bad'>Heart disease predicted{sub}</div>"
    else:
        box = "<div class='ek-box ek-good'>No heart disease predicted</div>"
    return f"""
<hr class='ek-hr'>
{box}
<div class='ek-row'>
  <div class='ek-left'>
    <div class='ek-label'>Heart disease risk</div>
    <div class='ek-pct'>{pct}</div>
    <div class='ek-track'><div class='ek-fill' style='width:{bar:.1f}%'></div></div>
  </div>
  <div class='ek-right'>
    <ul class='ek-list'>
      <li>ET-KAN risk probability: <b>{pct}</b> (decision threshold τ = {CFG['tau']})</li>
      <li>Extra Trees part: {p_et:.1%} | KAN part: {p_kan:.1%} | fusion weight w = {CFG['w']}</li>
    </ul>
  </div>
</div>"""


def predict(age, sex, chest_pain, resting_bp, cholesterol, fbs, rest_ecg, max_hr, ex_angina, oldpeak, st_slope):
    required = {"Sex": sex, "Chest pain type": chest_pain, "Fasting blood sugar": fbs, "Resting ECG": rest_ecg,
                "Exercise-induced angina": ex_angina, "ST slope": st_slope}
    missing = [name for name, v in required.items() if v is None or v == ""]
    if missing:
        raise gr.Error("Please fill in all required fields (marked *). Missing: " + ", ".join(missing) + ".")
    age = min(150.0, max(1.0, float(age if age is not None else 54)))
    model_age = float(min(max(age, AGE_MIN), AGE_MAX))
    row = pd.DataFrame([{
        "age": model_age, "sex": int(sex), "chest pain type": int(chest_pain), "resting bp s": float(resting_bp),
        "cholesterol": float(cholesterol), "fasting blood sugar": int(fbs), "resting ecg": int(rest_ecg),
        "max heart rate": float(max_hr), "exercise angina": int(ex_angina), "oldpeak": float(oldpeak),
        "ST slope": int(st_slope)}], columns=RAW_COLS)
    z = PP.transform(row)                                   # the authors' preprocessing (fitted on training data)
    p_et = float(MODEL.et.predict_proba(z)[0, 1])
    p_kan = float(MODEL.kan.predict_proba(z)[0, 1])
    p_model = CFG["w"] * p_et + (1 - CFG["w"]) * p_kan      # ET-KAN soft voting

    # KAN explanation: each feature's contribution to the log-odds vs the average training patient
    contrib = {}
    for i, col in enumerate(FEATURE_NAMES):
        g = raw_group(col)
        contrib[g] = contrib.get(g, 0.0) + float(MODEL.kan.edge_function(i, z[:, i])[0]) - B["kan_baseline"][i]
    tbl = (pd.DataFrame({"Feature": list(contrib), "Contribution to log-odds": list(contrib.values())})
           .sort_values("Contribution to log-odds", key=np.abs, ascending=False).reset_index(drop=True))
    tbl["Effect"] = np.where(tbl["Contribution to log-odds"] > 0,
                             "raises risk vs average patient", "lowers risk vs average patient")
    tbl["Contribution to log-odds"] = tbl["Contribution to log-odds"].round(3)
    p, tbl = age_extrapolate(p_model, tbl, age, model_age)          # only changes ages outside 28–77
    positive = p >= CFG["tau"]

    fig = contribution_chart(tbl)
    values = row.iloc[0].to_dict()
    checks = reliability_checks(age, model_age, values, z)
    values = {**values, "age": float(age)}                             # the explanation shows the entered age
    html = result_html(p, p_et, p_kan, positive, checks, main_factor(tbl, values) if positive else None,
                       (model_age, p_model, age) if age != model_age else None)
    details = details_markdown(p, positive, checks, tbl, values)
    return html, details, fig, tbl, gr.update(visible=True)


# ---------- screening mode (second ET-KAN, trained on the CDC BRFSS 2022 survey, Part L) ----------
S = SCR.load() if SCR.AVAILABLE else None


def screening_result_html(p, p_et, p_kan, positive, mf, values):
    pct, bar, tau = f"{p:.1%}", max(0.0, min(1.0, p)) * 100, S["cfg"]["tau"]
    if positive:
        sub = (f"<div class='ek-sub'>Main contributing factor: <b>{mf[1]}: {SCR.describe(mf[0], values)[0]}</b> "
               f"({mf[2]:.0%} of the factors that raised the risk)</div>" if mf else "")
        box = f"<div class='ek-box ek-bad'>High risk of heart disease{sub}</div>"
    else:
        box = "<div class='ek-box ek-good'>Low risk of heart disease</div>"
    return f"""
<hr class='ek-hr'>
{box}
<div class='ek-row'>
  <div class='ek-left'>
    <div class='ek-label'>Heart disease risk</div>
    <div class='ek-pct'>{pct}</div>
    <div class='ek-track'><div class='ek-fill' style='width:{bar:.1f}%'></div></div>
  </div>
  <div class='ek-right'>
    <ul class='ek-list'>
      <li>ET-KAN risk probability: <b>{pct}</b> (decision threshold τ = {tau}; average adult in the survey: {S['prevalence']:.1%})</li>
      <li>Extra Trees part: {p_et:.1%} | KAN part: {p_kan:.1%} | fusion weight w = {S['cfg']['w']}</li>
    </ul>
  </div>
</div>"""


def predict_screening(age, height, weight, *answers):
    keys = [k for k, _, _ in SCR.QUESTIONS]
    missing = [SCR.REQUIRED[k] for k, a in zip(keys, answers) if a is None or a == ""]
    if missing:
        raise gr.Error("Please fill in all required fields (marked *). Missing: " + ", ".join(missing) + ".")
    age = min(150.0, max(1.0, float(age if age is not None else 50)))
    bmi = SCR.bmi_from(height or 170, weight or 75)
    p, p_et, p_kan, tbl, values = SCR.predict(S, age, bmi, dict(zip(keys, [int(a) for a in answers])))
    positive = p >= S["cfg"]["tau"]
    html = screening_result_html(p, p_et, p_kan, positive, SCR.main_factor(tbl) if positive else None, values)
    md = f"BMI: **{bmi:.1f} kg/m²**\n\n" + SCR.details_markdown(S, p, positive, tbl, values)
    fig = contribution_chart(tbl, "Why? KAN contributions compared with an average adult")
    return html, md, fig, tbl.drop(columns="key"), gr.update(visible=True)


# ---------- comparison mode: ET-KAN vs CardioTransfer-X (Ughakpoteni et al., 2026) ----------
C = CMP.load() if CMP.AVAILABLE else None


def thesis_risk(age, sex, cp, bp, chol, fbs, ecg, hr, ang, op, sl):
    """Risk of the thesis ET-KAN (same computation as the clinical mode)."""
    age = min(150.0, max(1.0, float(age if age is not None else 54)))
    model_age = float(min(max(age, AGE_MIN), AGE_MAX))
    row = pd.DataFrame([{
        "age": model_age, "sex": int(sex), "chest pain type": int(cp), "resting bp s": float(bp),
        "cholesterol": float(chol), "fasting blood sugar": int(fbs), "resting ecg": int(ecg),
        "max heart rate": float(hr), "exercise angina": int(ang), "oldpeak": float(op),
        "ST slope": int(sl)}], columns=RAW_COLS)
    z = PP.transform(row)
    p = CFG["w"] * float(MODEL.et.predict_proba(z)[0, 1]) + (1 - CFG["w"]) * float(MODEL.kan.predict_proba(z)[0, 1])
    tbl = pd.DataFrame({"Feature": ["age"], "Contribution to log-odds": [0.0]})
    return age_extrapolate(p, tbl, age, model_age)[0]


def predict_compare(age, sex, cp, bp, chol, fbs, ecg, hr, ang, op, sl, ca, thal):
    required = {"Sex": sex, "Chest pain type": cp, "Fasting blood sugar": fbs, "Resting ECG": ecg,
                "Exercise-induced angina": ang, "ST slope": sl, "Major vessels": ca, "Thallium test": thal}
    missing = [n for n, v in required.items() if v is None or v == ""]
    if missing:
        raise gr.Error("Please fill in all required fields (marked *). Missing: " + ", ".join(missing) + ".")
    age = float(age if age is not None else 54)
    p_thesis = thesis_risk(age, sex, cp, bp, chol, fbs, ecg, hr, ang, op, sl)
    p_paper, p_same = CMP.predict(C, age, sex, cp, bp, hr, ang, op, sl, ca, thal)
    rows = [("Your ET-KAN (thesis model)", p_thesis, CFG["tau"], "11 clinical attributes"),
            ("ET-KAN (same data as the paper)", p_same, C["etkan_same_data"]["tau"], "the paper's 10 attributes"),
            ("CardioTransfer-X (paper's model)", p_paper, C["xgb_threshold"], "the paper's 10 attributes")]
    agree = len({p >= t for _, p, t, _ in rows}) == 1
    box = ("<div class='ek-box ek-good' style='font-size:1.2rem'>All three models agree.</div>" if agree else
           "<div class='ek-box ek-bad' style='font-size:1.2rem'>The models disagree for this patient.</div>")
    return ("<hr class='ek-hr'>" + box, CMP.chart(rows),
            CMP.results_table(rows)[["Model", "Heart disease risk", "Prediction"]],
            CMP.benchmark_table(C), gr.update(visible=True))


# ---------- look of the Streamlit app ----------
CSS = """
.gradio-container {max-width: 1200px !important; margin: auto !important;}
#ek-title h1 {font-size: 2.75rem; font-weight: 700; margin-bottom: .2rem;}
#ek-predict, #ek-predict-s, #ek-predict-c {max-width: 110px;}
.ek-hr {border: none; border-top: 1px solid rgba(49,51,63,.2); margin: 1rem 0 1.2rem;}
.ek-row {display: flex; gap: 2rem; flex-wrap: wrap;}
.ek-left {flex: 1 1 240px;}
.ek-right {flex: 2 1 420px;}
.ek-label {font-size: .9rem; opacity: .8;}
.ek-pct {font-size: 2.25rem; line-height: 1.3; margin-bottom: .6rem;}
.ek-track {height: 8px; border-radius: 4px; background: rgba(49,51,63,.12); overflow: hidden;}
.ek-fill {height: 100%; background: #1c83e1; border-radius: 4px;}
.ek-box {padding: .9rem 1.1rem; border-radius: .5rem; font-size: 1.6rem; font-weight: 600; margin-bottom: .8rem;}
.ek-bad {background: rgba(255,43,43,.09); color: #7d353b;}
.ek-sub {font-size: 1rem; font-weight: 400; margin-top: .35rem;}
.ek-good {background: rgba(33,195,84,.1); color: #177233;}
.ek-warn {margin-top: .6rem; padding: .8rem 1rem; border-radius: .5rem; background: rgba(255,227,18,.12); color: #926c05;}
.ek-list {margin: 0; padding-left: 1.2rem; line-height: 1.8;}
.ek-caption {font-size: .875rem; opacity: .6; margin-top: 1.5rem;}
footer {display: none !important;}
"""

THEME = gr.themes.Default(
    primary_hue=gr.themes.Color(c50="#fff1f1", c100="#ffe1e1", c200="#ffc7c7", c300="#ffa0a0", c400="#ff6b6b",
                                c500="#ff4b4b", c600="#ed2b2b", c700="#c81e1e", c800="#a51d1d", c900="#881f1f",
                                c950="#4b0a0a"),
    font=[gr.themes.GoogleFont("Source Sans 3"), "sans-serif"],
    radius_size="md",
)


def build_demo():
    with gr.Blocks(title="ET-KAN heart disease risk") as demo:
        gr.Markdown("# ET-KAN: heart disease risk prediction", elem_id="ek-title")
        gr.Markdown("Hybrid of **Extra Trees** and a **Kolmogorov–Arnold Network**. "
                    "Choose a mode, enter the data and press **Predict** to estimate the heart disease risk.")
        with gr.Tabs():
            with gr.Tab("Clinical mode: I have exercise stress test results"):
                with gr.Row():
                    with gr.Column():
                        age = gr.Number(value=54, minimum=1, maximum=150, step=1, precision=0, label="Age (years)")
                        sex = gr.Dropdown(SEX, value=None, label="Sex *", info="Required")
                        cp = gr.Dropdown(CHEST_PAIN, value=None, label="Chest pain type (asymptomatic = no chest pain) *", info="Required")
                        bp = gr.Number(value=130.0, minimum=0, maximum=300, label="Resting blood pressure (mm Hg)")
                        chol = gr.Number(value=240.0, minimum=0, maximum=1000,
                                         label="Serum cholesterol (mg/dl), below 200 is normal; enter 0 if not measured")
                        fbs = gr.Dropdown(YES_NO, value=None, label="Fasting blood sugar > 120 mg/dl *", info="Required")
                    with gr.Column():
                        ecg = gr.Dropdown(REST_ECG, value=None, label="Resting ECG *", info="Required")
                        hr = gr.Number(value=140.0, minimum=30, maximum=250, label="Maximum heart rate achieved (bpm), normal from 60 to 202")
                        ang = gr.Dropdown(YES_NO, value=None, label="Exercise-induced angina *", info="Required")
                        op = gr.Number(value=1.0, minimum=-5, maximum=10, step=0.1, label="Oldpeak (ST depression during exercise vs. rest, mm): 0 = none, 0.5 = mild, 2+ = marked; 1 mm or more is abnormal")
                        sl = gr.Dropdown(ST_SLOPE, value=None, label="ST slope (shape of the ST segment on the ECG during exercise) *", info="Required")
                gr.Markdown("<span style='color:#ff4b4b'>*</span> Required field")
                btn = gr.Button("Predict", variant="primary", size="md", elem_id="ek-predict")

                result = gr.HTML()
                details = gr.Markdown()
                with gr.Row(visible=False) as explain:
                    with gr.Column():
                        plot = gr.Plot(show_label=False)
                    with gr.Column():
                        gr.Markdown("**Feature contributions (KAN)**")
                        tab = gr.Dataframe(show_label=False, interactive=False)

                inputs = [age, sex, cp, bp, chol, fbs, ecg, hr, ang, op, sl]
                btn.click(predict, inputs=inputs, outputs=[result, details, plot, tab, explain])
                if B.get("examples"):
                    gr.Examples(examples=B["examples"], inputs=inputs, label="Example patients from the test set")

            if S is not None:
                with gr.Tab("Screening mode: no medical tests"):
                    gr.Markdown("For adults without test results. The model was trained on the answers of "
                                "286,130 US adults (CDC BRFSS 2022 survey).")
                    qs = {}
                    with gr.Row():
                        with gr.Column():
                            s_age = gr.Number(value=50, minimum=1, maximum=150, step=1, precision=0, label="Age (years)")
                            s_h = gr.Number(value=170.0, minimum=100, maximum=230, label="Height (cm)")
                            s_w = gr.Number(value=75.0, minimum=25, maximum=300, label="Weight (kg)")
                            for k, q, opts in SCR.QUESTIONS[:3]:
                                qs[k] = gr.Dropdown(opts, value=None, label=q + " *", info="Required")
                        with gr.Column():
                            for k, q, opts in SCR.QUESTIONS[3:]:
                                qs[k] = gr.Dropdown(opts, value=None, label=q + " *", info="Required")
                    gr.Markdown("<span style='color:#ff4b4b'>*</span> Required field")
                    s_btn = gr.Button("Predict", variant="primary", size="md", elem_id="ek-predict-s")
                    s_result = gr.HTML()
                    s_details = gr.Markdown()
                    with gr.Row(visible=False) as s_explain:
                        with gr.Column():
                            s_plot = gr.Plot(show_label=False)
                        with gr.Column():
                            gr.Markdown("**Answer contributions (KAN)**")
                            s_tab = gr.Dataframe(show_label=False, interactive=False)
                    s_inputs = [s_age, s_h, s_w] + [qs[k] for k, _, _ in SCR.QUESTIONS]
                    s_btn.click(predict_screening, inputs=s_inputs, outputs=[s_result, s_details, s_plot, s_tab, s_explain])
            if C is not None:
                with gr.Tab("Comparison mode: ET-KAN vs the paper's model"):
                    gr.Markdown(f"Compare the prediction of **ET-KAN** with the model of **{CMP.PAPER}** for the same patient.")
                    with gr.Row():
                        with gr.Column():
                            c_age = gr.Number(value=54, minimum=1, maximum=150, step=1, precision=0, label="Age (years)")
                            c_sex = gr.Dropdown(SEX, value=None, label="Sex *", info="Required")
                            c_cp = gr.Dropdown(CHEST_PAIN, value=None, label="Chest pain type (asymptomatic = no chest pain) *", info="Required")
                            c_bp = gr.Number(value=130.0, minimum=0, maximum=300, label="Resting blood pressure (mm Hg)")
                            c_chol = gr.Number(value=240.0, minimum=0, maximum=1000, label="Serum cholesterol (mg/dl); enter 0 if not measured")
                            c_fbs = gr.Dropdown(YES_NO, value=None, label="Fasting blood sugar > 120 mg/dl *", info="Required")
                            c_ca = gr.Dropdown(CMP.CA, value=None, label=CMP.CA_LABEL + " *", info="Required (paper's model only)")
                        with gr.Column():
                            c_ecg = gr.Dropdown(REST_ECG, value=None, label="Resting ECG *", info="Required")
                            c_hr = gr.Number(value=140.0, minimum=30, maximum=250, label="Maximum heart rate achieved (bpm)")
                            c_ang = gr.Dropdown(YES_NO, value=None, label="Exercise-induced angina *", info="Required")
                            c_op = gr.Number(value=1.0, minimum=-5, maximum=10, step=0.1, label="Oldpeak (ST depression during exercise vs. rest, mm)")
                            c_sl = gr.Dropdown(ST_SLOPE, value=None, label="ST slope *", info="Required")
                            c_thal = gr.Dropdown(CMP.THAL, value=None, label=CMP.THAL_LABEL + " *", info="Required (paper's model only)")
                    gr.Markdown("<span style='color:#ff4b4b'>*</span> Required field")
                    c_btn = gr.Button("Compare", variant="primary", size="md", elem_id="ek-predict-c")
                    c_result = gr.HTML()
                    with gr.Column(visible=False) as c_out:
                        with gr.Row():
                            with gr.Column(scale=3):
                                c_plot = gr.Plot(show_label=False)
                            with gr.Column(scale=2):
                                c_tab = gr.Dataframe(show_label=False, interactive=False)
                        gr.Markdown("#### Test performance on the paper's own data")
                        c_bench = gr.Dataframe(show_label=False, interactive=False)
                        gr.Markdown(CMP.BENCH_NOTE)
                        with gr.Accordion("About the models", open=False):
                            gr.Markdown(CMP.ABOUT)
                    c_inputs = [c_age, c_sex, c_cp, c_bp, c_chol, c_fbs, c_ecg, c_hr, c_ang, c_op, c_sl, c_ca, c_thal]
                    c_btn.click(predict_compare, inputs=c_inputs, outputs=[c_result, c_plot, c_tab, c_bench, c_out])
    return demo


if __name__ == "__main__":
    build_demo().launch(theme=THEME, css=CSS)
