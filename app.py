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

# ZeroGPU Spaces require at least one @spaces.GPU function; this placeholder is never called,
# so every prediction runs on CPU and uses no GPU quota. Ignored when `spaces` is not installed.
try:
    import spaces

    @spaces.GPU(duration=1)
    def _zerogpu_placeholder():
        pass
except ImportError:
    pass

BUNDLE_PATH = os.environ.get("ETKAN_MODEL", "etkan_model.pkl")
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


CHEST_PAIN = [("Typical angina", 1), ("Atypical angina", 2), ("Non-anginal pain", 3), ("Asymptomatic", 4)]
REST_ECG = [("Normal", 0), ("ST-T wave abnormality", 1), ("Left ventricular hypertrophy", 2)]
ST_SLOPE = [("Upsloping", 1), ("Flat", 2), ("Downsloping", 3)]
YES_NO = [("No", 0), ("Yes", 1)]
SEX = [("Female", 0), ("Male", 1)]
AGE_MIN, AGE_MAX = 28, 77   # age range of the training patients

DISCLAIMER = "Research prototype for a bachelor thesis. Not a medical device and not medical advice."


# ---------- applicability warnings (Part H.9 / Part G of the notebook) ----------
NUM_LABELS = {"resting bp s": ("Resting blood pressure", "mm Hg"), "cholesterol": ("Cholesterol", "mg/dl"),
              "max heart rate": ("Maximum heart rate", "bpm"), "oldpeak": ("Oldpeak", "mm")}


def applicability_warnings(values, z):
    """Warnings for patients unlike the training patients. Uses B["applicability"]; returns [] for older model files."""
    A = B.get("applicability")
    msgs = []
    if values["cholesterol"] == 0:
        msgs.append("Cholesterol was not recorded (0). In testing, the model was less accurate for such patients "
                    "(88 % vs 97 %), so treat this estimate with more caution.")
    if not A:
        return msgs
    for c, (name, unit) in NUM_LABELS.items():
        v = values[c]
        if c in ("cholesterol", "resting bp s") and v == 0:
            continue                                       # 0 = not measured, handled above
        lo, hi = A["ranges"][c]
        if v < lo or v > hi:
            msgs.append(f"{name} {v:g} {unit} is outside the range seen in training ({lo:g}–{hi:g} {unit}), "
                        f"so this estimate is less reliable.")
    d = float(A["nn"].kneighbors(z, n_neighbors=A["k"])[0].mean())
    if d > A["distance_threshold"]:
        msgs.append("This patient's combination of values is unusual compared with the training patients. "
                    "In testing, predictions for such patients were less accurate (75 % vs 96 %).")
    return msgs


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


def result_html(p, p_et, p_kan, positive, age, model_age, extra_warnings=()):
    """Big percentage + progress bar (left) and coloured verdict box + details (right), as in the Streamlit app."""
    pct = f"{p:.1%}"
    bar = max(0.0, min(1.0, p)) * 100
    if positive:
        box = "<div class='ek-box ek-bad'>Heart disease predicted</div>"
    else:
        box = "<div class='ek-box ek-good'>No heart disease predicted</div>"
    warn = ""
    if model_age != age:
        warn = (f"<div class='ek-warn'>The model was trained on patients aged {AGE_MIN}–{AGE_MAX}. An age of "
                f"{age:g} is outside that range, so it was treated as {model_age:g} for this prediction; "
                f"the estimate is less reliable.</div>")
    for msg in extra_warnings:
        warn += f"<div class='ek-warn'>{msg}</div>"
    return f"""
<hr class='ek-hr'>
<div class='ek-row'>
  <div class='ek-left'>
    <div class='ek-label'>Heart disease risk</div>
    <div class='ek-pct'>{pct}</div>
    <div class='ek-track'><div class='ek-fill' style='width:{bar:.1f}%'></div></div>
    {warn}
  </div>
  <div class='ek-right'>
    {box}
    <ul class='ek-list'>
      <li>ET-KAN risk probability: <b>{pct}</b> (decision threshold τ = {CFG['tau']})</li>
      <li>Extra Trees part: {p_et:.1%} | KAN part: {p_kan:.1%} | fusion weight w = {CFG['w']}</li>
    </ul>
  </div>
</div>"""


def predict(age, sex, chest_pain, resting_bp, cholesterol, fbs, rest_ecg, max_hr, ex_angina, oldpeak, st_slope):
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
    p = CFG["w"] * p_et + (1 - CFG["w"]) * p_kan            # ET-KAN soft voting
    positive = p >= CFG["tau"]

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

    fig = contribution_chart(tbl)
    html = result_html(p, p_et, p_kan, positive, age, model_age, applicability_warnings(row.iloc[0].to_dict(), z))
    return html, fig, tbl, gr.update(visible=True)


# ---------- look of the Streamlit app ----------
CSS = """
.gradio-container {max-width: 1200px !important; margin: auto !important;}
#ek-title h1 {font-size: 2.75rem; font-weight: 700; margin-bottom: .2rem;}
#ek-predict {max-width: 110px;}
.ek-hr {border: none; border-top: 1px solid rgba(49,51,63,.2); margin: 1rem 0 1.2rem;}
.ek-row {display: flex; gap: 2rem; flex-wrap: wrap;}
.ek-left {flex: 1 1 240px;}
.ek-right {flex: 2 1 420px;}
.ek-label {font-size: .9rem; opacity: .8;}
.ek-pct {font-size: 2.25rem; line-height: 1.3; margin-bottom: .6rem;}
.ek-track {height: 8px; border-radius: 4px; background: rgba(49,51,63,.12); overflow: hidden;}
.ek-fill {height: 100%; background: #1c83e1; border-radius: 4px;}
.ek-box {padding: 1rem 1.1rem; border-radius: .5rem; font-size: 1.6rem; font-weight: 600; margin-bottom: .8rem;}
.ek-bad {background: rgba(255,43,43,.09); color: #7d353b;}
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
                    "Enter a patient's data and press **Predict** to estimate their heart disease risk.")
        with gr.Row():
            with gr.Column():
                age = gr.Number(value=54, minimum=1, maximum=150, step=1, precision=0, label="Age (years)")
                sex = gr.Dropdown(SEX, value=1, label="Sex")
                cp = gr.Dropdown(CHEST_PAIN, value=4, label="Chest pain type")
                bp = gr.Number(value=130.0, minimum=0, maximum=300, label="Resting blood pressure (mm Hg)")
                chol = gr.Number(value=240.0, minimum=0, maximum=1000,
                                 label="Serum cholesterol (mg/dl); enter 0 if not measured")
                fbs = gr.Dropdown(YES_NO, value=0, label="Fasting blood sugar > 120 mg/dl")
            with gr.Column():
                ecg = gr.Dropdown(REST_ECG, value=0, label="Resting ECG")
                hr = gr.Number(value=140.0, minimum=30, maximum=250, label="Maximum heart rate achieved (bpm)")
                ang = gr.Dropdown(YES_NO, value=0, label="Exercise-induced angina")
                op = gr.Number(value=1.0, minimum=-5, maximum=10, step=0.1, label="Oldpeak (ST depression, mm)")
                sl = gr.Dropdown(ST_SLOPE, value=2, label="ST slope (peak exercise)")
        btn = gr.Button("Predict", variant="primary", size="md", elem_id="ek-predict")

        result = gr.HTML()
        with gr.Row(visible=False) as explain:
            with gr.Column():
                plot = gr.Plot(show_label=False)
            with gr.Column():
                gr.Markdown("**Feature contributions (KAN)**")
                tab = gr.Dataframe(show_label=False, interactive=False)

        inputs = [age, sex, cp, bp, chol, fbs, ecg, hr, ang, op, sl]
        btn.click(predict, inputs=inputs, outputs=[result, plot, tab, explain])
        if B.get("examples"):
            gr.Examples(examples=B["examples"], inputs=inputs, label="Example patients from the test set")
        gr.HTML(f"<div class='ek-caption'>{DISCLAIMER}</div>")
    return demo


if __name__ == "__main__":
    build_demo().launch(theme=THEME, css=CSS)
