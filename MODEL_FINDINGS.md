# Deep Analysis (Phase 2) — Modelling & Decision Economics

This layer goes past *describing* attrition to *predicting* it and deciding what to do.
Everything below is reproducible with `python deep_analysis.py`.

---

## 1. Is the signal real? (significance testing)

Eyeballing a rate gap isn't evidence. Every headline gap was tested:

| Variable | Test | p-value | Verdict |
|---|---|---|---|
| Overtime | χ² | 8×10⁻²¹ | significant |
| Job role | χ² | 3×10⁻¹⁵ | significant |
| Stock option level | χ² | 4×10⁻¹³ | significant |
| Marital status | χ² | 9×10⁻¹¹ | significant |
| Department | χ² | 5×10⁻³ | significant |
| Monthly income (leavers vs stayers) | Welch t | 4×10⁻¹³ | significant |
| Age | Welch t | 1×10⁻⁸ | significant |

**Talking point:** "I didn't just report that Sales leaves more — I confirmed each gap is statistically significant, so I'm not chasing noise."

---

## 2. Predictive model — evaluated *correctly*

The target is imbalanced (16% leave), so **accuracy is a trap**: predicting "nobody leaves" scores 84% and is useless. I report ROC-AUC and PR-AUC instead.

| Model | ROC-AUC | PR-AUC (random = 0.16) |
|---|---|---|
| **Logistic Regression** (class-weighted) | **0.81** | **0.55** |
| Random Forest | 0.77 | 0.44 |

![ROC and PR](charts/m1_roc_pr.png)

The simpler, fully interpretable model won — worth saying out loud, because it means every prediction can be explained to HR. At a recall-oriented threshold (0.45) it catches **66% of actual leavers** at 36% precision — the deliberate trade-off when missing a leaver costs more than a false alarm.

![Confusion matrix](charts/m2_confusion.png)

**Talking point:** "Accuracy would've read 84% and meant nothing. On an imbalanced target I lead with PR-AUC and pick the threshold from the business cost of a miss, not the default 0.5."

---

## 3. What actually carries signal (permutation importance)

Permutation importance (drop in ROC-AUC when a feature is shuffled) — more honest than tree impurity, and it agrees with the descriptive layer:

![Importance](charts/m3_importance.png)

`OverTime` dominates (≈0.10), far ahead of `JobRole`, `YearsSinceLastPromotion`, `MaritalStatus`, and `MonthlyIncome`. The model independently rediscovered overtime as the #1 lever.

**Talking point:** "I used permutation importance, not raw tree importance, because impurity importance is biased toward high-cardinality features."

---

## 4. Will a retention programme actually pay?

The mature question isn't "who's at risk" — it's "is fixing it worth the money." Targeting the validated **141-person High-risk tier** (≈62 expected departures/yr) at ₹18,000/employee:

![Break-even](charts/m4_breakeven.png)

| Turnover cost | Effectiveness needed to break even |
|---|---|
| 12 months' salary | ~64% |
| 18 months' salary | ~43% |
| 24 months' salary | ~32% |

**The finding:** at typical programme costs, intervention only pays if it cuts at-risk attrition by **~30–43%**, depending on how turnover cost is valued. So the model's real job is to keep the programme **tightly targeted to this tier**, never company-wide.

**Talking point:** "A junior analyst says 'intervene.' I quantified the exact bar the programme has to clear — that's a go/no-go HR can take to finance."

---

## Honest limitations (say these before they ask)
- ROC-AUC 0.81 is *useful, not spectacular* — this dataset has no single dominant predictor, so individual correlations are all weak (<0.18). The value is in combining them.
- The cost model rests on adjustable assumptions (replacement cost, programme effectiveness); I show the sensitivity rather than hiding one number.
- Results are on a single dataset with no temporal split — I'd want time-ordered validation before deploying for real.
