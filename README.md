# NovaTech Solutions — Employee Attrition Analysis

**Turning 1,470 employee records into a ₹-quantified retention decision.**

A 16.1% attrition rate — 60% above the 10% industry benchmark — is bleeding NovaTech.
This project doesn't stop at *"which department leaves most."* It identifies **who** is at risk,
**why**, and **whether intervening pays for itself**.

🔗 **[Open the interactive dashboard →](https://OmYourUsername.github.io/hr-attrition-analysis/dashboard.html)**
*(segment explorer + a retention-ROI simulator you can drag)*

---

## The headline finding

A transparent 5-factor risk score sorts the workforce into tiers that **track real attrition almost perfectly**:

| Risk tier | Employees | Actual attrition |
|---|---|---|
| 🟢 Low | 715 | 7.7% |
| 🟠 Medium | 614 | 19.5% |
| 🔴 **High** | **141** | **44.0%** |

![Risk validation](charts/q21_risk.png)

**So what:** instead of a blanket policy, HR can target **141 people (~10% of staff)** who are
**5.7× more likely to leave** than the safe tier. The dashboard converts that into a rupee figure.

---

## What's inside

```
├── README.md
├── HR_Attrition_Analysis.xlsx   # all 25 answers as LIVE Excel formulas (COUNTIFS/AVERAGEIFS/CORREL) + dashboard
├── analysis.py                  # reproducible — answers all 25 questions, builds every chart
├── deep_analysis.py             # modelling: significance tests, ROC-AUC, importance, break-even
├── MODEL_FINDINGS.md            # Phase-2 writeup with interview talking points
├── dashboard.html               # interactive decision tool (no dependencies)
├── charts/                      # generated visualisations
├── outputs/high_risk_employees.csv   # the 141-person shortlist HR acts on
└── HR_Analytics_Final_Dataset.xlsx
```

> **Two ways to read the analysis:** `HR_Attrition_Analysis.xlsx` is the Excel-native version — click any
> result cell to see the live formula. `analysis.py` is the Python version. Both compute the same 25 answers
> from the same raw data.

Run it yourself:
```bash
pip install pandas matplotlib seaborn openpyxl
python analysis.py
```

---

## Key visuals

| Overtime is the #1 driver | Tenure danger zone |
|---|---|
| ![](charts/q4_overtime.png) | ![](charts/q19_tenure.png) |

| Role-level risk spread (16×) | Overtime × Work-Life Balance |
|---|---|
| ![](charts/q14_roles.png) | ![](charts/q11_heatmap.png) |

---

## All 25 questions answered

### Basic (Q1–Q10)
| # | Question | Answer |
|---|---|---|
| 1 | Overall attrition rate | **16.1%** (237 / 1,470) |
| 2 | Highest-attrition department | **Sales — 20.6%** (vs R&D 13.8%) |
| 3 | Income, leavers vs stayers | ₹4,787 vs ₹6,833 — leavers earn **30% less** |
| 4 | Overtime workers & their attrition | 416 (28%); **30.5%** leave vs 10.4% non-OT |
| 5 | Worst age group | **18–25 → 35.8%** |
| 6 | Most common role | Sales Executive (326) |
| 7 | Avg job satisfaction | 2.73 / 4 (Sales 2.75, R&D 2.73, HR 2.60) |
| 8 | Leavers by job level | L1 **26.3%** (143) ≫ L2 9.7%, L3 14.7%, L4 4.7%, L5 7.2% |
| 9 | Job-hoppers (>3 prior firms) | 30.4%; attrition 18.8% vs 15.0% |
| 10 | Gender | Male 17.0% vs Female 14.8% — small gap |

### Medium (Q11–Q20)
| # | Question | Answer |
|---|---|---|
| 11 | Overtime × Work-Life Balance | Worst cell (OT + WLB=1) hits **45.5%**; OT roughly triples attrition at every WLB level |
| 12 | Salary hike, leavers vs stayers | 15.1% vs 15.2% — **no meaningful difference** (a useful null result) |
| 13 | Promotion stagnation | Leavers 1.9 yrs vs stayers 2.2 — *not* the driver here |
| 14 | Role scorecard | Sales Rep **39.8%** → Research Director 2.5% (**16× spread**) |
| 15 | Stock options | Level 0 **24.4%** vs Level 1/2 ~8–9% — having *any* grant matters most |
| 16 | Distance from home | Rises from 13.8% (<5km) to **22.1%** (21–29km); jump at the 11km mark |
| 17 | Sales deep-dive | Sales 20.6%; **overtime in Sales = 37.5% vs 13.8%** — OT is Sales' dominant lever |
| 18 | Training frequency | **0 sessions = 27.8%** (worst); relationship is non-linear, not "more = better" |
| 19 | Tenure danger zones | **Year 0–1 = 34.9%** — the single biggest window |
| 20 | Relationship satisfaction | Single leavers 2.54 vs single stayers 2.86 — social ties matter most for singles |

### Advanced (Q21–Q25)
| # | Question | Answer |
|---|---|---|
| 21 | Attrition risk score | Validated: Low 7.7% · Med 19.5% · High 44.0%; the composite score correlates **0.289** with attrition |
| 22 | Top correlates | TotalWorkingYears, JobLevel, YearsInCurrentRole, MonthlyIncome, Age — all *protective*. Note: **every single variable is weak (<0.18); the composite score beats them all** |
| 23 | Executive KPIs | 16.1% overall · Sales worst dept · Sales Rep worst role · Overtime top driver · 30% pay gap · 141 high-risk |
| 24 | "Perfect storm" persona | The 141-strong High tier: typically OT + bottom-quartile pay + low satisfaction → **44% leave**. (The strict 4-way intersection is only 7 people — too small to act on, so the tier is the usable unit.) |
| 25 | Tenure cohort analysis | Engagement scores stay flat (~2.7) while attrition collapses 34.9% → 6.5% with tenure — the story is **early-tenure survivorship, not engagement decay** |

---

## Deep analysis (Phase 2) — modelling & decision economics

Beyond the descriptive questions, [`MODEL_FINDINGS.md`](MODEL_FINDINGS.md) adds the rigour most portfolios skip:

- **Significance testing** — every headline gap confirmed real (χ²/t-test, all p < 0.005), not eyeballed.
- **A predictive model evaluated correctly** — Logistic Regression at **ROC-AUC 0.81 / PR-AUC 0.55**, reported with PR-AUC and a cost-chosen threshold because *accuracy is a trap on a 16% target*.
- **Permutation importance** — the model independently confirms Overtime as the #1 driver.
- **Break-even economics** — a retention programme at ₹18k/employee only pays if it cuts at-risk attrition **~30–43%**, so the model's job is tight targeting, not company-wide rollout.

| Model performance (ROC + PR) | Does intervention pay? |
|---|---|
| ![](charts/m1_roc_pr.png) | ![](charts/m4_breakeven.png) |

Run it: `pip install scikit-learn scipy` then `python deep_analysis.py`

---

## Methodology & honest caveats

- **Preprocessing** per the brief: dropped 3 zero-variance columns (`EmployeeCount`, `Over18`, `StandardHours`), set `EmployeeNumber` as index, treated ordinal scales as ordered.
- **Risk score** is deliberately *interpretable* (additive thresholds, no black-box ML) so HR can explain any flag. It's validated against actual attrition, not assumed.
- **Correlations are weak individually** — this dataset has no single smoking gun, which is *why* the composite score and segment interactions matter. Reporting that honestly is the point.
- **Cost model** uses an adjustable replacement-cost benchmark (50–200% of salary in HR literature); the dashboard lets you test your own assumption rather than hiding one.

---

*Dataset: 1,470 employees × 35 variables (IBM-style HR attrition). Analysis and dashboard by Om Abhale.*
