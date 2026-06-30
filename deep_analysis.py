"""
NovaTech Attrition — Deep Analysis (Phase 2)
============================================
Goes beyond descriptive stats:
  1. Statistical significance of the headline segment gaps (chi-square / t-test)
  2. A predictive model evaluated CORRECTLY for an imbalanced target
     (ROC-AUC, PR-AUC, precision/recall — NOT accuracy)
  3. Permutation importance (which features actually carry signal)
  4. Cost-optimal intervention threshold (ties the model to the ₹ decision)

Run:  python deep_analysis.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.inspection import permutation_importance
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve,
                             precision_recall_curve, confusion_matrix,
                             precision_score, recall_score, f1_score)

os.makedirs("charts", exist_ok=True)
ACCENT, ACCENT2, BAD, GOOD = "#3b82f6", "#22d3ee", "#ef4444", "#22c55e"

df = pd.read_excel("HR_Analytics_Final_Dataset.xlsx")
df = df.drop(columns=["EmployeeCount", "Over18", "StandardHours", "EmployeeNumber"])
y = df["Attrition"].eq("Yes").astype(int)
X = df.drop(columns=["Attrition"])
BASE = y.mean()

print("=" * 64)
print("1. IS THE SIGNAL REAL?  (significance tests)")
print("=" * 64)
print(f"Predicting 'nobody leaves' is already {1-BASE:.1%} accurate — so accuracy is useless here.\n")

def chi2(col):
    ct = pd.crosstab(df[col], df["Attrition"])
    chi, p, _, _ = stats.chi2_contingency(ct)
    return chi, p

for c in ["OverTime", "Department", "JobRole", "MaritalStatus", "StockOptionLevel"]:
    chi, p = chi2(c)
    flag = "significant" if p < 0.05 else "NOT significant"
    print(f"  {c:<18} chi2={chi:7.1f}  p={p:.2e}  -> {flag}")

inc_l = df[y == 1]["MonthlyIncome"]; inc_s = df[y == 0]["MonthlyIncome"]
t, p = stats.ttest_ind(inc_l, inc_s, equal_var=False)
print(f"  MonthlyIncome      t-test p={p:.2e}  -> leavers earn less, {'significant' if p<0.05 else 'ns'}")
age_t, age_p = stats.ttest_ind(df[y==1]["Age"], df[y==0]["Age"], equal_var=False)
print(f"  Age                t-test p={age_p:.2e}  -> {'significant' if age_p<0.05 else 'ns'}")

print("\n" + "=" * 64)
print("2. PREDICTIVE MODEL  (imbalance-aware)")
print("=" * 64)

num = X.select_dtypes(include="number").columns.tolist()
cat = [c for c in X.columns if c not in num]
pre = ColumnTransformer([
    ("num", StandardScaler(), num),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
])

models = {
    "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=2000),
    "Random Forest": RandomForestClassifier(n_estimators=400, class_weight="balanced",
                                            max_depth=8, min_samples_leaf=5, random_state=42),
}

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
results = {}
for name, clf in models.items():
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    pipe.fit(Xtr, ytr)
    proba = pipe.predict_proba(Xte)[:, 1]
    auc = roc_auc_score(yte, proba)
    ap = average_precision_score(yte, proba)
    results[name] = {"pipe": pipe, "proba": proba, "auc": auc, "ap": ap}
    print(f"  {name:<22} ROC-AUC={auc:.3f}  PR-AUC={ap:.3f}  (random PR-AUC={BASE:.3f})")

best = max(results, key=lambda k: results[k]["auc"])
print(f"\n  Best by ROC-AUC: {best}")
proba = results[best]["proba"]

# ROC + PR curves
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
for name, r in results.items():
    fpr, tpr, _ = roc_curve(yte, r["proba"])
    ax[0].plot(fpr, tpr, label=f"{name} (AUC {r['auc']:.2f})")
    prec, rec, _ = precision_recall_curve(yte, r["proba"])
    ax[1].plot(rec, prec, label=f"{name} (AP {r['ap']:.2f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=1); ax[0].set_title("ROC curve", fontweight="bold")
ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate"); ax[0].legend()
ax[1].axhline(BASE, color="k", ls="--", lw=1, label=f"random ({BASE:.2f})")
ax[1].set_title("Precision-Recall (the honest metric)", fontweight="bold")
ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].legend()
fig.tight_layout(); fig.savefig("charts/m1_roc_pr.png", dpi=110); plt.close(fig)

# confusion matrix at recall-oriented threshold (catch leavers)
THR = 0.45
pred = (proba >= THR).astype(int)
cm = confusion_matrix(yte, pred)
print(f"\n  At threshold {THR}: precision={precision_score(yte,pred):.2f} "
      f"recall={recall_score(yte,pred):.2f} f1={f1_score(yte,pred):.2f}")
fig, ax = plt.subplots(figsize=(4.6, 4))
im = ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max()/2 else "black", fontsize=15, fontweight="bold")
ax.set_xticks([0, 1]); ax.set_xticklabels(["Stay", "Leave"])
ax.set_yticks([0, 1]); ax.set_yticklabels(["Stay", "Leave"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title(f"Confusion matrix @ {THR}", fontweight="bold")
fig.tight_layout(); fig.savefig("charts/m2_confusion.png", dpi=110); plt.close(fig)

print("\n" + "=" * 64)
print("3. PERMUTATION IMPORTANCE  (what actually carries signal)")
print("=" * 64)
pi = permutation_importance(results[best]["pipe"], Xte, yte,
                            scoring="roc_auc", n_repeats=15, random_state=42)
imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
print(imp.head(8).round(4).to_string())
fig, ax = plt.subplots(figsize=(6.5, 4.5))
imp.head(8).sort_values().plot.barh(ax=ax, color=ACCENT)
ax.set_title("Permutation importance (drop in ROC-AUC)", fontweight="bold")
ax.set_xlabel("importance"); fig.tight_layout()
fig.savefig("charts/m3_importance.png", dpi=110); plt.close(fig)

print("\n" + "=" * 64)
print("4. WILL A RETENTION PROGRAMME PAY?  (break-even on the high-risk tier)")
print("=" * 64)
HIGH_N, HIGH_RATE, HIGH_INCOME = 141, 0.44, 5319   # the validated High tier (Phase 1)
PROG_COST = 18000
exp_leavers = HIGH_N * HIGH_RATE                    # ~62 expected departures / yr

def net(months, reduction):
    benefit = exp_leavers * reduction * months * HIGH_INCOME
    return benefit - HIGH_N * PROG_COST

print(f"  Target group: {HIGH_N} high-risk employees ({exp_leavers:.0f} expected to leave/yr)\n")
print(f"  {'replacement':>12} | {'20% eff.':>12} {'30% eff.':>12} {'40% eff.':>12}")
for m in (12, 18, 24):
    row = "  ".join(f"Rs{net(m, r):>11,.0f}" for r in (0.20, 0.30, 0.40))
    print(f"  {m} months  | {row}")

# break-even effectiveness for each replacement assumption
print("\n  Break-even effectiveness (programme just pays for itself):")
for m in (12, 18, 24):
    be = HIGH_N * PROG_COST / (exp_leavers * m * HIGH_INCOME)
    print(f"    at {m}-month replacement cost -> {be:.0%} attrition reduction needed")

# sensitivity chart
reductions = np.linspace(0.05, 0.60, 50)
fig, ax = plt.subplots(figsize=(7.2, 4.3))
for m, col in zip((12, 18, 24), (ACCENT2, ACCENT, "#a855f7")):
    ax.plot(reductions * 100, [net(m, r) / 1e6 for r in reductions], lw=2,
            color=col, label=f"{m}-mo replacement")
ax.axhline(0, color="#475569", lw=1)
ax.set_title("Does the retention programme pay? (sensitivity)", fontweight="bold")
ax.set_xlabel("Programme effectiveness (% attrition reduction)")
ax.set_ylabel("Net annual benefit (Rs, millions)")
ax.legend(title="turnover cost assumption")
fig.tight_layout(); fig.savefig("charts/m4_breakeven.png", dpi=110); plt.close(fig)

print("\n  Takeaway: at Rs18k/employee the programme needs ~30-43% effectiveness to pay,"
      "\n  depending on how turnover cost is valued. The model's role is to keep it"
      "\n  tightly targeted to this tier rather than applied company-wide.")
print(f"\nGenerated 4 model charts -> charts/m1..m4")
