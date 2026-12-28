"""Trains the CardioTransfer-X XGBoost model (Ughakpoteni et al., 2026) exactly as in the authors' code
(run 42: pre-train on Hungary/Switzerland/VA, fine-tune on Cleveland), plus ET-KAN on the same data,
and saves both for the interface (cardiotransferx_model.pkl)."""
import sys, json, numpy as np, pandas as pd, cloudpickle, xgboost as xgb, sklearn
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from imblearn.over_sampling import SMOTE

MAIN = sys.argv[1]
df_A = pd.read_csv(f"{MAIN}/Cleveland+Hungary+VA_long_beach+Switzerland.csv")
df_B = pd.read_csv(f"{MAIN}/Heart_disease_cleveland.csv", encoding="utf-8-sig")
df_A = df_A[df_A["dataset"] != "Cleveland"].rename(columns={"thalch": "thalach", "num": "target"}).drop(columns=["id", "dataset"])
df_A["target"] = (df_A["target"] > 0).astype(int)
maps = {"sex": {"Male": 1, "Female": 0}, "cp": {"typical angina": 0, "atypical angina": 1, "non-anginal": 2, "asymptomatic": 3},
        "fbs": {True: 1, False: 0}, "restecg": {"normal": 0, "st-t abnormality": 1, "lv hypertrophy": 2},
        "exang": {True: 1, False: 0}, "slope": {"upsloping": 0, "flat": 1, "downsloping": 2},
        "thal": {"normal": 1, "fixed defect": 2, "reversable defect": 3}}
for c, m in maps.items(): df_A[c] = df_A[c].map(m)
FEATS = ["sex", "age", "ca", "thalach", "cp", "exang", "trestbps", "thal", "slope", "oldpeak"]

def split_3way(df, rs):
    X, y = df[FEATS], df["target"]
    Xtr, Xt, ytr, yt = train_test_split(X, y, test_size=0.2, random_state=rs, stratify=y)
    Xva, Xte, yva, yte = train_test_split(Xt, yt, test_size=0.5, random_state=rs, stratify=yt)
    return Xtr, ytr, Xva, yva, Xte, yte

PRE  = dict(colsample_bytree=0.7, learning_rate=0.01, max_depth=8, n_estimators=300, reg_alpha=0.1, reg_lambda=0.5, subsample=1.0)
FINE = dict(colsample_bytree=0.7, learning_rate=0.009, max_depth=6, n_estimators=300, reg_alpha=0.1, reg_lambda=1.5, subsample=1.0)
RS = 42
a, b = split_3way(df_A, RS), split_3way(df_B, RS)
sm = SMOTE(sampling_strategy="auto", random_state=42)
XAr, yAr = sm.fit_resample(a[0], a[1]); XBr, yBr = sm.fit_resample(b[0], b[1])
pre = xgb.XGBClassifier(**PRE, eval_metric="logloss", random_state=42, early_stopping_rounds=50, n_jobs=1)
pre.fit(XAr, yAr, eval_set=[(a[2], a[3])], verbose=False)
fine = xgb.XGBClassifier(**FINE, eval_metric="logloss", random_state=42, early_stopping_rounds=50, n_jobs=1)
fine.fit(XBr, yBr, eval_set=[(b[2], b[3])], xgb_model=pre.get_booster(), verbose=False)
Xte, yte = b[4], b[5].values
p_x = fine.predict_proba(Xte)[:, 1]

# ET-KAN on the same data (Cleveland + multi-hospital training patients), tuned by 5-fold CV as in the notebook
def make_kan(k, C):
    return make_pipeline(StandardScaler(), SplineTransformer(n_knots=k, degree=3, extrapolation="linear"), LogisticRegression(C=C, max_iter=5000))
ET_GRID = [dict(max_features=mf, min_samples_leaf=l) for mf in ("sqrt", 0.5) for l in (1, 3, 8)]
KAN_GRID = [dict(knots=k, C=c) for k in (4, 6) for c in (0.1, 0.3, 1.0)]
folds = []
for tr, va in StratifiedKFold(5, shuffle=True, random_state=RS).split(b[0], b[1]):
    Xa, ya = SMOTE(random_state=42).fit_resample(b[0].iloc[tr], b[1].iloc[tr])
    folds.append((pd.concat([Xa, XAr]), pd.concat([ya, yAr]), b[0].iloc[va], b[1].values[va]))
y_all = np.concatenate([f[3] for f in folds])
etp = {j: np.concatenate([ExtraTreesClassifier(n_estimators=300, random_state=RS, n_jobs=-1, **g).fit(x, y).predict_proba(v)[:, 1] for x, y, v, _ in folds]) for j, g in enumerate(ET_GRID)}
kp = {i: np.concatenate([make_kan(g["knots"], g["C"]).fit(x, y).predict_proba(v)[:, 1] for x, y, v, _ in folds]) for i, g in enumerate(KAN_GRID)}
best, key = None, (-1, -1)
for j, ge in enumerate(ET_GRID):
    for i, gk in enumerate(KAN_GRID):
        for w in np.round(np.arange(0.1, 0.91, 0.1), 2):
            p = w * etp[j] + (1 - w) * kp[i]; auc = roc_auc_score(y_all, p)
            for t in np.round(np.arange(0.30, 0.71, 0.05), 2):
                k2 = (accuracy_score(y_all, (p >= t).astype(int)), auc)
                if k2 > key: key, best = k2, dict(**ge, **gk, w=float(w), tau=float(t))
Xall, yall = pd.concat([XBr, XAr]), pd.concat([yBr, yAr])
et = ExtraTreesClassifier(n_estimators=1000, max_features=best["max_features"], min_samples_leaf=best["min_samples_leaf"], random_state=RS, n_jobs=-1).fit(Xall, yall)
kan = make_kan(best["knots"], best["C"]).fit(Xall, yall)
p_e = best["w"] * et.predict_proba(Xte)[:, 1] + (1 - best["w"]) * kan.predict_proba(Xte)[:, 1]

bundle = dict(
    feats=FEATS, xgb_json=bytes(fine.get_booster().save_raw("json")), xgb_threshold=0.5,
    etkan_same_data=dict(et=et, kan=kan, w=best["w"], tau=best["tau"], cfg=best),
    test_split42=dict(n=int(len(yte)), acc_cardiotransferx=float(accuracy_score(yte, p_x >= 0.5)),
                      acc_etkan=float(accuracy_score(yte, p_e >= best["tau"]))),
    # mean over 30 distinct splits, from ETKAN_vs_CardioTransferX_Ughakpoteni2026_Cleveland.ipynb (Part B)
    benchmark={"ET-KAN": dict(Accuracy=0.8602, F1=0.8359, Recall=0.8048, Specificity=0.9059, AUC=0.9254),
               "CardioTransfer-X": dict(Accuracy=0.8269, F1=0.8250, Recall=0.8929, Specificity=0.7725, AUC=0.9140)},
    versions=dict(sklearn=sklearn.__version__, xgboost=xgb.__version__))
with open("cardiotransferx_model.pkl", "wb") as f: cloudpickle.dump(bundle, f)
print("ET-KAN cfg:", best, "| split-42 test:", bundle["test_split42"], "| versions:", bundle["versions"])
