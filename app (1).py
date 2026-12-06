"""ET-KAN heart-disease risk interface (Gradio).
Loads the trained model saved by Part G of the thesis notebook (etkan_model.pkl).
Works inside Colab (imported by the notebook) and as a standalone app (python app.py / Hugging Face Spaces)."""
import os
import numpy as np
import pandas as pd
import cloudpickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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

def predict(age, sex, chest_pain, resting_bp, cholesterol, fbs, rest_ecg, max_hr, ex_angina, oldpeak, st_slope):
    """Returns (probabilities for gr.Label, result text, contribution chart, contribution table)."""
    row = pd.DataFrame([{
        "age": float(age), "sex": int(sex), "chest pain type": int(chest_pain), "resting bp s": float(resting_bp),
        "cholesterol": float(cholesterol), "fasting blood sugar": int(fbs), "resting ecg": int(rest_ecg),
        "max heart rate": float(max_hr), "exercise angina": int(ex_angina), "oldpeak": float(oldpeak),
        "ST slope": int(st_slope)}], columns=RAW_COLS)
    z = PP.transform(row)                                   # the authors' preprocessing (fitted on training data)
    p_et = float(MODEL.et.predict_proba(z)[0, 1])
    p_kan = float(MODEL.kan.predict_proba(z)[0, 1])
    p = CFG["w"] * p_et + (1 - CFG["w"]) * p_kan            # ET-KAN soft voting
    positive = p >= CFG["tau"]

    # KAN explanation: each feature's additive contribution to the log-odds
    contrib = {}
    for i, col in enumerate(FEATURE_NAMES):
        g = raw_group(col)
        # contribution relative to the average training patient (positive = more risk than average)
        contrib[g] = contrib.get(g, 0.0) + float(MODEL.kan.edge_function(i, z[:, i])[0]) - B["kan_baseline"][i]
    tbl = (pd.DataFrame({"Feature": list(contrib), "Contribution to log-odds": list(contrib.values())})
           .sort_values("Contribution to log-odds", key=np.abs, ascending=False).reset_index(drop=True))
    tbl["Effect"] = np.where(tbl["Contribution to log-odds"] > 0, "raises risk vs average patient", "lowers risk vs average patient")
    tbl["Contribution to log-odds"] = tbl["Contribution to log-odds"].round(3)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    t = tbl.iloc[::-1]
    ax.barh(t["Feature"], t["Contribution to log-odds"],
            color=["#d62728" if v > 0 else "#1f77b4" for v in t["Contribution to log-odds"]])
    ax.axvline(0, color="k", lw=0.7)
    ax.set_xlabel("contribution to log-odds (red raises risk, blue lowers it)")
    ax.set_title("Why? KAN feature contributions compared with an average patient")
    fig.tight_layout()

    verdict = "**Heart disease predicted**" if positive else "**No heart disease predicted**"
    text = (f"### {verdict}\n"
            f"- ET-KAN risk probability: **{p:.1%}** (decision threshold τ = {CFG['tau']})\n"
            f"- Extra Trees part: {p_et:.1%} | KAN part: {p_kan:.1%} | fusion weight w = {CFG['w']}\n\n"
            f"*Research prototype for a bachelor thesis. Not a medical device and not medical advice.*")
    return {"Heart disease": p, "No heart disease": 1 - p}, text, fig, tbl


def build_demo():
    import gradio as gr
    with gr.Blocks(title="ET-KAN heart disease risk") as demo:
        gr.Markdown("# ET-KAN: heart disease risk prediction\n"
                    "Hybrid of **Extra Trees** and a **Kolmogorov–Arnold Network**, trained on the 952 training "
                    "patients of the 1,190-patient Statlog + Cleveland + Hungary dataset with the base paper's "
                    "preprocessing. Enter a patient's data and press **Predict**.")
        with gr.Row():
            with gr.Column():
                age = gr.Slider(28, 77, value=54, step=1, label="Age (years)")
                sex = gr.Radio(SEX, value=1, label="Sex")
                cp = gr.Dropdown(CHEST_PAIN, value=4, label="Chest pain type")
                bp = gr.Number(value=130, minimum=0, maximum=220, label="Resting blood pressure (mm Hg)")
                chol = gr.Number(value=240, minimum=0, maximum=650,
                                 label="Serum cholesterol (mg/dl); 0 = not measured, as in the dataset")
                fbs = gr.Radio(YES_NO, value=0, label="Fasting blood sugar > 120 mg/dl")
            with gr.Column():
                ecg = gr.Dropdown(REST_ECG, value=0, label="Resting ECG")
                hr = gr.Number(value=140, minimum=60, maximum=210, label="Maximum heart rate achieved")
                ang = gr.Radio(YES_NO, value=0, label="Exercise-induced angina")
                op = gr.Number(value=1.0, minimum=-3, maximum=7, step=0.1, label="Oldpeak (ST depression)")
                sl = gr.Dropdown(ST_SLOPE, value=2, label="ST slope (peak exercise)")
                btn = gr.Button("Predict", variant="primary")
        inputs = [age, sex, cp, bp, chol, fbs, ecg, hr, ang, op, sl]
        with gr.Row():
            lab = gr.Label(num_top_classes=2, label="Prediction")
            txt = gr.Markdown()
        with gr.Row():
            plot = gr.Plot(label="Explanation")
            tab = gr.Dataframe(label="Feature contributions (KAN)")
        btn.click(predict, inputs=inputs, outputs=[lab, txt, plot, tab])
        gr.Examples(examples=B["examples"], inputs=inputs, label="Example patients from the test set")
    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)), ssr_mode=False)
