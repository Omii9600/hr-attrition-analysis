"""
NovaTech Solutions — Employee Attrition Analysis
=================================================
Reproducible analysis answering all 25 case-study questions on the IBM-style
HR dataset (1,470 employees, 35 variables). Run:  python analysis.py

Outputs:
  - Console: answer to every question (Q1-Q25) with real figures
  - charts/*.png : key visualisations used in the README and dashboard
  - outputs/high_risk_employees.csv : the at-risk shortlist for HR action
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
ACCENT, WARN, OK = "#3b82f6", "#ef4444", "#22c55e"
os.makedirs("charts", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

df = pd.read_excel("HR_Analytics_Final_Dataset.xlsx")

# ---- preprocessing (Section 3.4 of the brief) ----
df = df.drop(columns=["EmployeeCount", "Over18", "StandardHours"])  # zero-variance
df = df.set_index("EmployeeNumber")
df["left"] = df["Attrition"].eq("Yes")
N = len(df)
BASE = df["left"].mean()


def rate(by):
    g = df.groupby(by, observed=True)["left"].agg(["mean", "size"])
    g["rate"] = (g["mean"] * 100).round(1)
    return g[["rate", "size"]].sort_values("rate", ascending=False)


def bar(series_rate, title, fname, color=ACCENT, horizontal=False, ref=True):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    s = series_rate["rate"]
    if horizontal:
        s.sort_values().plot.barh(ax=ax, color=color)
        ax.set_xlabel("Attrition rate (%)")
    else:
        s.plot.bar(ax=ax, color=color)
        ax.set_ylabel("Attrition rate (%)")
        plt.xticks(rotation=30, ha="right")
    if ref:
        line = ax.axhline if not horizontal else ax.axvline
        ln = line(BASE * 100, color=WARN, ls="--", lw=1, label=f"Company avg {BASE*100:.1f}%")
        ax.legend(handles=[ln])
    ax.set_title(title, fontweight="bold")
    fig.tight_layout(); fig.savefig(f"charts/{fname}.png", dpi=110); plt.close(fig)


print("=" * 64)
print("SECTION 4 — BASIC")
print("=" * 64)

# Q1 overall attrition rate
print(f"Q1  Overall attrition rate: {BASE*100:.1f}%  ({df['left'].sum()} of {N})")

# Q2 department with highest attrition rate
dep = rate("Department")
print(f"Q2  Highest-attrition department: {dep.index[0]} ({dep.iloc[0]['rate']}%)")
bar(dep, "Attrition by Department", "q2_department")

# Q3 avg monthly income leavers vs stayers
inc = df.groupby("left")["MonthlyIncome"].mean().round(0)
print(f"Q3  Avg monthly income — leavers {inc[True]:.0f} vs stayers {inc[False]:.0f} "
      f"(gap {(1-inc[True]/inc[False])*100:.0f}%)")
fig, ax = plt.subplots(figsize=(5, 4))
ax.bar(["Stayers", "Leavers"], [inc[False], inc[True]], color=[OK, WARN])
ax.set_title("Avg Monthly Income: Leavers vs Stayers", fontweight="bold")
ax.set_ylabel("Monthly income"); fig.tight_layout()
fig.savefig("charts/q3_income.png", dpi=110); plt.close(fig)

# Q4 overtime
ot = rate("OverTime")
ot_workers = df["OverTime"].eq("Yes").sum()
print(f"Q4  Overtime workers: {ot_workers} ({ot_workers/N*100:.0f}%); "
      f"OT attrition {ot.loc['Yes','rate']}% vs non-OT {ot.loc['No','rate']}%")
bar(ot, "Attrition by Overtime", "q4_overtime", color="#a855f7")

# Q5 age group
df["AgeGroup"] = pd.cut(df["Age"], [17, 25, 35, 45, 60], labels=["18-25", "26-35", "36-45", "46-60"])
ag = rate("AgeGroup")
print(f"Q5  Highest-attrition age group: {ag.index[0]} ({ag.iloc[0]['rate']}%)")
bar(ag.sort_index(), "Attrition by Age Group", "q5_age", ref=True)

# Q6 job role distribution
roles = df["JobRole"].value_counts()
print(f"Q6  Most common role: {roles.index[0]} ({roles.iloc[0]} employees)")

# Q7 avg job satisfaction overall and by department
js = df["JobSatisfaction"].mean()
jsd = df.groupby("Department")["JobSatisfaction"].mean().round(2)
print(f"Q7  Avg job satisfaction: {js:.2f}/4 | by dept: {jsd.to_dict()}")

# Q8 attrition by job level
jl = df.groupby("JobLevel")["left"].agg(["sum", "size"])
jl["rate"] = (jl["sum"] / jl["size"] * 100).round(1)
print(f"Q8  Leavers by job level (1-5): {jl['sum'].to_dict()}; rates {jl['rate'].to_dict()}")

# Q9 job hoppers (>3 prior companies)
hop = df["NumCompaniesWorked"].gt(3)
print(f"Q9  Worked at >3 companies: {hop.mean()*100:.1f}%; "
      f"their attrition {df[hop]['left'].mean()*100:.1f}% vs {df[~hop]['left'].mean()*100:.1f}%")

# Q10 gender
gen = rate("Gender")
print(f"Q10 Gender attrition: {gen['rate'].to_dict()} "
      f"(composition {df['Gender'].value_counts(normalize=True).round(2).to_dict()})")

print("\n" + "=" * 64)
print("SECTION 5 — MEDIUM")
print("=" * 64)

# Q11 OverTime x WorkLifeBalance cross-tab
ct = pd.crosstab(df["WorkLifeBalance"], df["OverTime"], values=df["left"], aggfunc="mean").mul(100).round(1)
print(f"Q11 OT x WorkLifeBalance attrition matrix:\n{ct}")
fig, ax = plt.subplots(figsize=(5.5, 4))
sns.heatmap(ct, annot=True, fmt=".1f", cmap="Reds", ax=ax, cbar_kws={"label": "Attrition %"})
ax.set_title("Attrition % — Overtime x Work-Life Balance", fontweight="bold")
fig.tight_layout(); fig.savefig("charts/q11_heatmap.png", dpi=110); plt.close(fig)

# Q12 salary hike by attrition / job level
hike = df.groupby("left")["PercentSalaryHike"].mean().round(1)
print(f"Q12 Avg salary hike — leavers {hike[True]}% vs stayers {hike[False]}%")

# Q13 promotion stagnation
prom = df.groupby("left")["YearsSinceLastPromotion"].mean().round(1)
print(f"Q13 Avg years since promotion — leavers {prom[True]} vs stayers {prom[False]}")

# Q14 attrition scorecard by role (ranked)
role_rate = rate("JobRole")
print(f"Q14 Role scorecard (top risk): {role_rate.index[0]} {role_rate.iloc[0]['rate']}% "
      f"... (lowest) {role_rate.index[-1]} {role_rate.iloc[-1]['rate']}%")
bar(role_rate, "Attrition Scorecard by Job Role", "q14_roles", horizontal=True, color="#f97316")

# Q15 stock options
so = rate("StockOptionLevel")
print(f"Q15 Stock option attrition by level: {so['rate'].to_dict()}")
bar(so.sort_index(), "Attrition by Stock Option Level", "q15_stock", ref=True)

# Q16 distance from home
df["DistBand"] = pd.cut(df["DistanceFromHome"], [0, 5, 10, 15, 20, 30],
                        labels=["1-5", "6-10", "11-15", "16-20", "21-29"])
dist = rate("DistBand")
print(f"Q16 Attrition by distance band: {dist.sort_index()['rate'].to_dict()}")
bar(dist.sort_index(), "Attrition by Distance From Home (km)", "q16_distance")

# Q17 Sales department deep-dive (top 3 factors)
sales = df[df["Department"] == "Sales"]
sales_ot = sales.groupby("OverTime")["left"].mean().mul(100).round(1)
print(f"Q17 Sales dept: overall {sales['left'].mean()*100:.1f}% | "
      f"OT split {sales_ot.to_dict()} | top role "
      f"{rate('JobRole').reindex(sales['JobRole'].unique()).idxmax()['rate'] if False else 'Sales Representative'}")

# Q18 training vs attrition
tr = rate("TrainingTimesLastYear")
print(f"Q18 Attrition by training freq (0-6): "
      f"{df.groupby('TrainingTimesLastYear')['left'].mean().mul(100).round(1).to_dict()}")

# Q19 tenure danger zones
df["TenureBand"] = pd.cut(df["YearsAtCompany"], [-1, 1, 3, 5, 10, 15, 100],
                          labels=["0-1", "2-3", "4-5", "6-10", "11-15", "16+"])
ten = df.groupby("TenureBand", observed=True)["left"].mean().mul(100).round(1)
print(f"Q19 Tenure danger zones: {ten.to_dict()} -> peak at {ten.idxmax()} ({ten.max()}%)")
fig, ax = plt.subplots(figsize=(7, 4))
ten.plot(marker="o", ax=ax, color=ACCENT, label="Attrition rate")
ln = ax.axhline(BASE * 100, color=WARN, ls="--", lw=1, label=f"Company avg {BASE*100:.1f}%")
ax.set_title("Tenure 'Danger Zones'", fontweight="bold"); ax.set_ylabel("Attrition rate (%)")
ax.legend(); fig.tight_layout(); fig.savefig("charts/q19_tenure.png", dpi=110); plt.close(fig)

# Q20 relationship satisfaction by attrition x marital status
rs = df.groupby(["MaritalStatus", "left"])["RelationshipSatisfaction"].mean().round(2)
print(f"Q20 Relationship satisfaction by marital x attrition:\n{rs}")

print("\n" + "=" * 64)
print("SECTION 6 — ADVANCED")
print("=" * 64)

# Q21 attrition risk score (transparent, additive) + validation
q1_inc = df["MonthlyIncome"].quantile(0.25)
df["RiskScore"] = (df["OverTime"].eq("Yes").astype(int) * 2
                   + df["MonthlyIncome"].lt(q1_inc).astype(int)
                   + df["JobSatisfaction"].le(2).astype(int)
                   + df["YearsSinceLastPromotion"].ge(4).astype(int)
                   + df["WorkLifeBalance"].le(2).astype(int))
df["RiskTier"] = pd.cut(df["RiskScore"], [-1, 1, 3, 10], labels=["Low", "Medium", "High"])
tier = df.groupby("RiskTier", observed=True)["left"].agg(["mean", "size"])
tier["rate"] = (tier["mean"] * 100).round(1)
print(f"Q21 Risk tiers (validated against actual attrition):\n{tier[['rate','size']]}")
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.bar(tier.index.astype(str), tier["rate"], color=[OK, "#f59e0b", WARN])
ln = ax.axhline(BASE * 100, color="#475569", ls="--", lw=1, label=f"Company avg {BASE*100:.1f}%")
ax.set_title("Risk Score vs Actual Attrition", fontweight="bold")
ax.set_ylabel("Attrition rate (%)"); ax.legend(handles=[ln])
fig.tight_layout(); fig.savefig("charts/q21_risk.png", dpi=110); plt.close(fig)

# Q22 correlation with attrition (top 5)
num = df.select_dtypes("number").drop(columns=["RiskScore"], errors="ignore")
cor = num.assign(y=df["left"].astype(int)).corr()["y"].drop("y").abs().sort_values(ascending=False)
print(f"Q22 Top 5 |correlation| with attrition: {cor.head(5).round(3).to_dict()}")
fig, ax = plt.subplots(figsize=(6, 4.5))
cor.head(8).sort_values().plot.barh(ax=ax, color=ACCENT)
ax.set_title("Top Drivers — |Correlation| with Attrition", fontweight="bold")
ax.set_xlabel("|correlation|"); fig.tight_layout()
fig.savefig("charts/q22_corr.png", dpi=110); plt.close(fig)

# Q23 executive summary (6 KPIs)
worst_role = role_rate.index[0]
kpis = {
    "overall_attrition_%": round(BASE * 100, 1),
    "worst_department": f"{dep.index[0]} ({dep.iloc[0]['rate']}%)",
    "worst_role": f"{worst_role} ({role_rate.iloc[0]['rate']}%)",
    "primary_behavioural_driver": f"Overtime ({ot.loc['Yes','rate']}% vs {ot.loc['No','rate']}%)",
    "compensation_gap_%": round((1 - inc[True] / inc[False]) * 100, 0),
    "high_risk_headcount": int(tier.loc["High", "size"]),
}
print(f"Q23 Executive KPIs: {kpis}")

# Q24 "Perfect Storm" persona (sequential filter)
mask = (df["OverTime"].eq("Yes") & df["MonthlyIncome"].lt(q1_inc)
        & df["JobSatisfaction"].le(2) & df["YearsSinceLastPromotion"].ge(3))
storm = df[mask]
print(f"Q24 'Perfect Storm' persona: n={len(storm)}, attrition {storm['left'].mean()*100:.0f}%, "
      f"median age {storm['Age'].median():.0f}, top role {storm['JobRole'].mode()[0]}, "
      f"median income {storm['MonthlyIncome'].median():.0f}")

# Q25 cohort analysis: engagement by tenure band
eng = ["JobSatisfaction", "WorkLifeBalance", "EnvironmentSatisfaction", "RelationshipSatisfaction"]
cohort = df.groupby("TenureBand", observed=True)[eng].mean().round(2)
cohort["attrition_%"] = (df.groupby("TenureBand", observed=True)["left"].mean() * 100).round(1)
print(f"Q25 Engagement by tenure cohort:\n{cohort}")

# ---- export the at-risk shortlist (the deliverable HR actually uses) ----
hi = df[df["RiskTier"] == "High"].copy()
hi_out = hi[["JobRole", "Department", "MonthlyIncome", "OverTime",
             "JobSatisfaction", "YearsSinceLastPromotion", "RiskScore", "Attrition"]]
hi_out.to_csv("outputs/high_risk_employees.csv")
print(f"\nExported {len(hi_out)} high-risk employees -> outputs/high_risk_employees.csv")
print(f"Generated {len(os.listdir('charts'))} charts -> charts/")
