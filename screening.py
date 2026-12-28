"""Screening mode of the ET-KAN interface: a second ET-KAN trained on the CDC BRFSS 2022 survey (Part L).
Shared by the Streamlit and the Gradio app. It needs no medical tests: age, sex, smoking, BMI and health questions."""
import os
import numpy as np
import pandas as pd
import cloudpickle

SCREEN_PATH = os.environ.get("ETKAN_SCREENING_MODEL", "etkan_screening_model.pkl")
AVAILABLE = os.path.exists(SCREEN_PATH)


def load(path=SCREEN_PATH):
    with open(path, "rb") as f:
        return cloudpickle.load(f)


# Options shown to the user: (label, value used by the model)
SMOKING = [("Never smoked", 0), ("Former smoker", 1), ("Smokes some days", 2), ("Smokes every day", 3)]
DIABETES = [("No", 0), ("Only during pregnancy", 1), ("Prediabetes / borderline", 2), ("Yes", 3)]
GEN_HEALTH = [("Excellent", 1), ("Very good", 2), ("Good", 3), ("Fair", 4), ("Poor", 5)]
YES_NO = [("No", 0), ("Yes", 1)]
SEX = [("Female", 0), ("Male", 1)]

# Questions in the model's feature order (key, question, options or None for numbers)
QUESTIONS = [
    ("sex", "Sex", SEX),
    ("smoking", "Smoking status", SMOKING),
    ("diabetes", "Have you ever been told you have diabetes?", DIABETES),
    ("stroke", "Have you ever had a stroke?", YES_NO),
    ("kidney", "Have you ever been told you have kidney disease?", YES_NO),
    ("copd", "COPD, emphysema or chronic bronchitis?", YES_NO),
    ("gen_health", "How is your general health?", GEN_HEALTH),
    ("diff_walk", "Serious difficulty walking or climbing stairs?", YES_NO),
]
REQUIRED = {k: q.split("?")[0].split(" (")[0] for k, q, _ in QUESTIONS}
NAMES = {"age": "Age", "sex": "Sex", "smoking": "Smoking", "bmi": "Body mass index (BMI)", "diabetes": "Diabetes",
         "stroke": "Previous stroke", "kidney": "Kidney disease", "copd": "COPD / chronic bronchitis",
         "gen_health": "General health",
         "diff_walk": "Difficulty walking"}


def bmi_from(height_cm, weight_kg):
    h = float(height_cm) / 100
    return float(weight_kg) / (h * h) if h > 0 else float("nan")


def predict(S, age, bmi, answers):
    """answers: dict key -> model value for every question. Returns p, p_et, p_kan, table, values."""
    M, cfg, feats = S["model"], S["cfg"], S["features"]
    lo, hi = S["ranges"]
    model_age = min(max(float(age), lo["age"]), hi["age"])      # BRFSS codes everyone aged 80+ as 80
    values = {"age": model_age, "bmi": min(max(float(bmi), lo["bmi"]), hi["bmi"]), **{k: float(v) for k, v in answers.items()}}
    x = np.array([[values[f] for f in feats]], dtype=np.float32)
    p_et = float(M.et.predict_proba(x)[0, 1])
    p_kan = float(M.kan.predict_proba(x)[0, 1])
    p = cfg["w"] * p_et + (1 - cfg["w"]) * p_kan
    contrib = [float(M.kan.edge_function(i, x[:, i])[0]) - S["kan_baseline"][i] for i in range(len(feats))]
    tbl = (pd.DataFrame({"Feature": [NAMES[f] for f in feats], "key": feats, "Contribution to log-odds": contrib})
           .sort_values("Contribution to log-odds", key=np.abs, ascending=False).reset_index(drop=True))
    tbl["Effect"] = np.select([tbl["Contribution to log-odds"] >= 0.005, tbl["Contribution to log-odds"] <= -0.005],
                              ["raises risk vs average adult", "lowers risk vs average adult"], "no effect")
    tbl["Contribution to log-odds"] = tbl["Contribution to log-odds"].round(3)
    values["age_entered"], values["bmi_entered"] = float(age), float(bmi)
    return p, p_et, p_kan, tbl, values


def checks(S, values):
    """Confidence factors (no message is shown; they only lower the confidence score)."""
    f = []
    if values["age_entered"] < 18:
        f.append(max(0.3, 1 - 0.05 * (18 - values["age_entered"])))   # the survey only includes adults
    lo, hi = S["ranges"]
    if not lo["bmi"] <= values["bmi_entered"] <= hi["bmi"]:
        f.append(0.85)
    return f


def _logit(q):
    q = min(max(q, 1e-6), 1 - 1e-6)
    return np.log(q / (1 - q))


def confidence(S, p, factors):
    """Like the clinical mode, but the distance to the (low) threshold is measured on the log-odds scale:
    a risk of 9% vs a threshold of 9% gives 0, a risk 2.5 log-odds away (about 12x the odds) gives the maximum."""
    tau = S["cfg"]["tau"]
    certainty = min(1.0, abs(_logit(p) - _logit(tau)) / 2.5)
    score = 50 + 50 * certainty
    for x in factors:
        score *= x
    score = int(round(min(100, max(0, score))))
    level = "High" if score >= 80 else "Medium" if score >= 60 else "Low"
    if certainty >= 0.6:
        why = f"The estimated risk ({p:.0%}) is far from the decision threshold ({tau:.0%})."
    elif certainty >= 0.3:
        why = f"The estimated risk ({p:.0%}) is moderately far from the decision threshold ({tau:.0%})."
    else:
        why = (f"The estimated risk ({p:.0%}) is close to the decision threshold ({tau:.0%}), so a small change "
               f"in the answers could change the result.")
    return score, level, why


def describe(key, v):
    """Readable value and a short medical note for risk factors."""
    lab = lambda opts, x: dict((b, a) for a, b in opts)[int(x)]
    if key == "age":
        a = v["age_entered"]
        return f"{a:g} years", "the risk of heart disease rises steeply with age" if a >= 55 else None
    if key == "bmi":
        b = v["bmi_entered"]
        return f"{b:.1f} kg/m²", ("obesity (BMI 30 or more) strains the heart and raises blood pressure, cholesterol "
                                  "and blood sugar" if b >= 30 else None)
    if key == "sex":
        return lab(SEX, v["sex"]), "men have a higher risk of coronary heart disease than women of the same age" if v["sex"] == 1 else None
    if key == "smoking":
        return lab(SMOKING, v["smoking"]), ("smoking damages the inner wall of the arteries and is one of the strongest "
                                            "preventable causes of heart disease" if v["smoking"] >= 1 else None)
    if key == "diabetes":
        return lab(DIABETES, v["diabetes"]), "diabetes damages blood vessels and roughly doubles the risk of heart disease" if v["diabetes"] >= 2 else None
    if key == "stroke":
        return lab(YES_NO, v["stroke"]), "a stroke shows that the arteries are already affected by atherosclerosis" if v["stroke"] else None
    if key == "kidney":
        return lab(YES_NO, v["kidney"]), "kidney disease and heart disease share causes and strongly raise each other's risk" if v["kidney"] else None
    if key == "copd":
        return lab(YES_NO, v["copd"]), "chronic lung disease is linked to heart disease, partly through smoking" if v["copd"] else None
    if key == "gen_health":
        return lab(GEN_HEALTH, v["gen_health"]), "people who rate their health as fair or poor more often have heart disease" if v["gen_health"] >= 4 else None
    if key == "diff_walk":
        return lab(YES_NO, v["diff_walk"]), "difficulty walking is often linked to heart and circulation problems" if v["diff_walk"] else None
    return "", None


MIN_EFFECT = 0.05   # contributions smaller than this (in log-odds) are too small to mention


def main_factor(tbl):
    pos = tbl[tbl["Contribution to log-odds"] >= MIN_EFFECT]
    if pos.empty:
        return None
    return pos.iloc[0]["key"], pos.iloc[0]["Feature"], pos.iloc[0]["Contribution to log-odds"] / pos["Contribution to log-odds"].sum()


def details_markdown(S, p, positive, tbl, values):
    score, level, why = confidence(S, p, checks(S, values))
    md = [f"#### Confidence: {score} / 100 ({level})", f"- {why}"]
    if positive:
        pos = tbl[tbl["Contribution to log-odds"] >= MIN_EFFECT]
        neg = tbl[tbl["Contribution to log-odds"] <= -MIN_EFFECT]
        md.append("\n#### Why a high risk was estimated")
        if pos.empty:
            md.append("No single answer raised the risk above that of an average adult; the result comes from the "
                      "combination of answers, which the Extra Trees part of the model captures.")
        else:
            total = pos["Contribution to log-odds"].sum()
            r0 = pos.iloc[0]
            val, note = describe(r0["key"], values)
            md.append(f"The answer that contributed **most** is **{r0['Feature']}: {val}**, which accounts for "
                      f"{r0['Contribution to log-odds'] / total:.0%} of the factors that raised the risk"
                      + (f": {note}." if note else ", compared with an average adult."))
            if len(pos) > 1:
                md.append("\nOther answers that raised the risk:")
                for _, r in pos.iloc[1:4].iterrows():
                    v2, n2 = describe(r["key"], values)
                    md.append(f"- **{r['Feature']}: {v2}** ({r['Contribution to log-odds'] / total:.0%})" + (f": {n2}." if n2 else "."))
            if not neg.empty:
                low = [f"{r['Feature']} ({describe(r['key'], values)[0]})" for _, r in neg.iloc[:2].iterrows()]
                md.append("\nAnswers that lowered the risk: " + ", ".join(low) + ".")
    return "\n".join(md)
