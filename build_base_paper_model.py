"""ET-KAN vs the base study (Ashraf et al., 2026, Scientific Reports), as in ETKAN_final_PartsA-L.ipynb, Part B.3:
both models are trained on the base study's 952 training patients with the authors' preprocessing (age bins,
one-hot encoding, standard scaling, K-Modes cluster label; split random_state=42), seed 0 (the frozen models of Part H).
  - ET-KAN: Extra Trees (1000 trees, max_features=0.5, gini) + single-layer B-spline KAN (6 knots, C=3), w=0.6, tau=0.4
  - Base study: stacking of RF(300) + ExtraTrees(550) + DecisionTree(depth 7) -> LogisticRegression(C=100), cv=5
Saves both for the interface (base_paper_model.pkl)."""
import sys, numpy as np, pandas as pd, cloudpickle, sklearn
from kmodes.kmodes import KModes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import StackingClassifier, RandomForestClassifier, ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score

df = pd.read_csv(sys.argv[1])
# --- Part A: the authors' preprocessing, unchanged ---
df['age_bin'] = pd.cut(df['age'], bins=[27, 39, 49, 59, 69, 77], labels=[0, 1, 2, 3, 4], include_lowest=True)
df = df[df['age_bin'].notna()]
df['age_bin'] = df['age_bin'].astype(int)
df.drop('age', axis=1, inplace=True)
df = df.fillna(df.mean())
df = pd.get_dummies(df, columns=['chest pain type', 'resting ecg', 'ST slope'], drop_first=True)
df = df.apply(pd.to_numeric, errors='coerce')
X = df.drop(columns=['target']); y = df['target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
NUM = ['age_bin', 'resting bp s', 'cholesterol', 'max heart rate', 'oldpeak']
scaler = StandardScaler()
X_train[NUM] = scaler.fit_transform(X_train[NUM]); X_test[NUM] = scaler.transform(X_test[NUM])
km = KModes(n_clusters=2, init="Huang", n_init=5, random_state=1)
X_train.insert(0, 'clusters', km.fit_predict(X_train)); X_test.insert(0, 'clusters', km.predict(X_test))
Xtr_p, Xte_p = X_train.astype(np.float32).values, X_test.astype(np.float32).values
yte = y_test.values

SEED = 0
# --- the base study's stacking (Part A, cells 50 & 53) ---
stack = StackingClassifier(estimators=[
    ('Random_Forest', RandomForestClassifier(n_estimators=300, max_depth=None, random_state=SEED, n_jobs=-1)),
    ('ExtraTrees', ExtraTreesClassifier(n_estimators=550, max_depth=None, random_state=SEED, n_jobs=-1)),
    ('DecisionTree', DecisionTreeClassifier(max_depth=7, random_state=SEED))],
    final_estimator=LogisticRegression(C=100, max_iter=100, penalty='l2', solver='liblinear', random_state=SEED), cv=5, n_jobs=-1)
stack.fit(X_train, y_train)
p_s = stack.predict_proba(X_test)[:, 1]

# --- ET-KAN with the configuration selected in Part B.2 ---
CFG = dict(max_features=0.5, criterion="gini", knots=6, C=3.0, w=0.6, tau=0.4)
et = ExtraTreesClassifier(n_estimators=1000, max_features=CFG["max_features"], criterion=CFG["criterion"], random_state=SEED, n_jobs=-1).fit(Xtr_p, y_train.values)
kan = make_pipeline(SplineTransformer(n_knots=CFG["knots"], degree=3, extrapolation="linear"),
                    LogisticRegression(C=CFG["C"], max_iter=5000)).fit(Xtr_p, y_train.values)
p_e = CFG["w"] * et.predict_proba(Xte_p)[:, 1] + (1 - CFG["w"]) * kan.predict_proba(Xte_p)[:, 1]

for n, p, t in [("ET-KAN", p_e, CFG["tau"]), ("Base study stacking", p_s, 0.5)]:
    print(f"{n:20s} test accuracy {accuracy_score(yte, p >= t):.4f} | recall {recall_score(yte, p >= t):.4f} | correct {int(((p >= t) == yte).sum())}/{len(yte)}")

bundle = dict(stack=stack, et=et, kan=kan, cfg=CFG, scaler=scaler, kmodes=km, num=NUM, columns=list(X_train.columns),
              km_columns=[c for c in X_train.columns if c != 'clusters'],
              # Table 4.2 of the thesis (Part B.3): 238 test patients, mean over seeds 0, 7, 123, 2024
              benchmark={"ET-KAN": dict(Accuracy=0.9538, Precision=0.9457, Recall=0.9683, Specificity=0.9375, F1=0.9569, MCC=0.9074, AUC=0.9773),
                         "Base study (stacking)": dict(Accuracy=0.9328, Precision=0.9453, Recall=0.9266, Specificity=0.9397, F1=0.9359, MCC=0.8655, AUC=0.9816)},
              sklearn=sklearn.__version__)
with open("base_paper_model.pkl", "wb") as f: cloudpickle.dump(bundle, f)
