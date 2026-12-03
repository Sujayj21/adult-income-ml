"""
Income Prediction with the Adult Census dataset.
Final Project — end-to-end ML pipeline: EDA, preprocessing, 3 models, evaluation.
"""
import json, warnings, time
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve, classification_report)
warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
RS = 42
FIG = "/Users/sujayj/Desktop/ML_Final_Project/figures"

t0 = time.time()
# ---------- Load ----------
from sklearn.datasets import fetch_openml
print("Loading Adult Census Income (OpenML)...")
ds = fetch_openml("adult", version=2, as_frame=True)
df = ds.frame.copy()
target = ds.target.name if ds.target.name else "class"
# target column name in v2 is 'class'
if "class" in df.columns: target = "class"
print("shape:", df.shape, "| target:", target)
df = df.replace("?", np.nan)
# target to binary
ycol = df[target].astype(str).str.strip()
y = (ycol.str.replace(".", "", regex=False) == ">50K").astype(int)
X = df.drop(columns=[target])
num_cols = X.select_dtypes(include=["number"]).columns.tolist()
cat_cols = [c for c in X.columns if c not in num_cols]
print(f"n_samples={len(X)}  n_features={X.shape[1]}  num={len(num_cols)} cat={len(cat_cols)}")
print("positive rate (>50K):", round(y.mean(),4))

# ---------- EDA figures ----------
# 1. class balance
plt.figure(figsize=(4.2,3.4))
vc = y.value_counts().sort_index()
plt.bar(["<=50K",">50K"], vc.values, color=["#4C72B0","#C44E52"])
for i,v in enumerate(vc.values): plt.text(i, v+300, f"{v:,}", ha="center", fontsize=9)
plt.title("Class balance"); plt.ylabel("count"); plt.tight_layout()
plt.savefig(f"{FIG}/fig1_class_balance.png", dpi=130); plt.close()

# 2. numeric distributions
plt.figure(figsize=(9,5))
for i,c in enumerate(num_cols[:6]):
    plt.subplot(2,3,i+1); sns.histplot(X[c].dropna(), bins=30, color="#4C72B0")
    plt.title(c, fontsize=9); plt.xlabel(""); plt.ylabel("")
plt.suptitle("Distributions of numeric features", y=1.02)
plt.tight_layout(); plt.savefig(f"{FIG}/fig2_numeric_dists.png", dpi=130, bbox_inches="tight"); plt.close()

# 3. correlation heatmap (numeric)
plt.figure(figsize=(5.5,4.6))
corr = X[num_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, square=True,
            cbar_kws={"shrink":.7}, annot_kws={"size":8})
plt.title("Numeric feature correlations"); plt.tight_layout()
plt.savefig(f"{FIG}/fig3_corr.png", dpi=130); plt.close()

# 4. income rate by education (top categorical insight)
plt.figure(figsize=(7.5,4))
edu = pd.DataFrame({"education":X["education"], "y":y})
rate = edu.groupby("education")["y"].mean().sort_values()
rate.plot(kind="barh", color="#55A868")
plt.xlabel("P(income > 50K)"); plt.title("Income rate by education level"); plt.tight_layout()
plt.savefig(f"{FIG}/fig4_income_by_education.png", dpi=130); plt.close()

# ---------- Preprocess + split ----------
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=RS, stratify=y)
num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
cat_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                     ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
pre = ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)])

models = {
 "Logistic Regression": LogisticRegression(max_iter=2000, C=1.0),
 "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=None,
                   n_jobs=-1, random_state=RS),
 "Gradient Boosting": HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08,
                   random_state=RS),
}

results = {}
roc_data = {}
for name, clf in models.items():
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    tt = time.time()
    pipe.fit(X_tr, y_tr)
    proba = pipe.predict_proba(X_te)[:,1]
    pred = (proba >= 0.5).astype(int)
    results[name] = {
        "accuracy": accuracy_score(y_te, pred),
        "precision": precision_score(y_te, pred),
        "recall": recall_score(y_te, pred),
        "f1": f1_score(y_te, pred),
        "roc_auc": roc_auc_score(y_te, proba),
        "train_time_s": round(time.time()-tt, 2),
    }
    fpr, tpr, _ = roc_curve(y_te, proba)
    roc_data[name] = (fpr, tpr, results[name]["roc_auc"])
    print(f"{name}: acc={results[name]['accuracy']:.4f} f1={results[name]['f1']:.4f} auc={results[name]['roc_auc']:.4f} ({results[name]['train_time_s']}s)")

# best model extras: confusion matrix + ROC + feature importance (RF)
best = max(results, key=lambda k: results[k]["roc_auc"])
print("BEST:", best)

# ROC curves
plt.figure(figsize=(5,4.2))
for name,(fpr,tpr,auc) in roc_data.items():
    plt.plot(fpr,tpr,label=f"{name} (AUC={auc:.3f})")
plt.plot([0,1],[0,1],"k--",lw=.8)
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC curves"); plt.legend(fontsize=8); plt.tight_layout()
plt.savefig(f"{FIG}/fig5_roc.png", dpi=130); plt.close()

# confusion matrix for best
best_pipe = Pipeline([("pre",pre),("clf",models[best])]).fit(X_tr,y_tr)
bp = best_pipe.predict(X_te)
cm = confusion_matrix(y_te, bp)
plt.figure(figsize=(3.8,3.3))
sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False,
            xticklabels=["<=50K",">50K"], yticklabels=["<=50K",">50K"])
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"Confusion matrix — {best}")
plt.tight_layout(); plt.savefig(f"{FIG}/fig6_confusion.png", dpi=130); plt.close()

# RF feature importances (aggregate OHE back to original feature)
rf_pipe = Pipeline([("pre",pre),("clf",models["Random Forest"])]).fit(X_tr,y_tr)
ohe = rf_pipe.named_steps["pre"].named_transformers_["cat"].named_steps["oh"]
feat_names = num_cols + list(ohe.get_feature_names_out(cat_cols))
imp = rf_pipe.named_steps["clf"].feature_importances_
agg = {}
for fn, iv in zip(feat_names, imp):
    base = fn if fn in num_cols else fn.split("_")[0]
    # map back: cat names were like 'education_Bachelors'
    if fn not in num_cols:
        base = fn.rsplit("_",1)[0] if "_" in fn else fn
        for c in cat_cols:
            if fn.startswith(c+"_"): base=c; break
    agg[base] = agg.get(base,0)+iv
imp_s = pd.Series(agg).sort_values(ascending=True).tail(12)
plt.figure(figsize=(6.5,4.2))
imp_s.plot(kind="barh", color="#8172B3")
plt.title("Random Forest — feature importance (aggregated)"); plt.xlabel("importance")
plt.tight_layout(); plt.savefig(f"{FIG}/fig7_importance.png", dpi=130); plt.close()

# save metrics + metadata
meta = {
 "n_samples": int(len(X)), "n_features": int(X.shape[1]),
 "num_features": num_cols, "cat_features": cat_cols,
 "positive_rate": float(y.mean()), "test_size": 0.2,
 "best_model": best, "results": results,
 "top_features": list(imp_s.index[::-1]),
 "classification_report_best": classification_report(y_te, bp, target_names=["<=50K",">50K"], output_dict=True),
}
json.dump(meta, open("/Users/sujayj/Desktop/ML_Final_Project/results.json","w"), indent=2)
print("DONE in", round(time.time()-t0,1), "s")
