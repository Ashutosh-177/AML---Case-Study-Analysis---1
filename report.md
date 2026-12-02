---
title: "Algorithmic Fairness & Risk Audit of the Automated Credit-Approval Pipeline"
subtitle: "Executive report to the Board of Directors, Home Credit Default Risk data"
author: "Ashutosh Kumar Singh  ·  Enrollment No. 92301733016  ·  Advance Machine Learning (AML)"
---

## 1. Executive summary

We audited the bank's automated approve/deny model on 307,511 historical applications (8.07% defaulted).
All results below are on a held-out test set of 61,503 applicants.

* **Accuracy is the wrong yardstick.** Approving everyone is 91.9% "accurate" but is the *most expensive* policy.
  Measured on a 5:1 cost matrix (an approved defaulter costs 5× a wrongly rejected good client), our cost-tuned
  LightGBM model **cuts expected losses by 18.6%** versus approve-all, and by **11.6%** versus the naive 0.5 cut-off.
* **The current model passes the four-fifths rule on paper, but only barely.** Applicants under 30 are approved at
  **80.0%** of the rate for the 60+ group, and applicants in the poorest-rated regions (Tier 3) at **82.0%** of the
  rate for Tier 1. On incoming, unlabelled applicants the under-30 ratio is already **0.79, a breach**.
* **Error rates are unequal.** Creditworthy applicants under 30 are wrongly rejected **8× as often** as creditworthy
  over-60s (18.5% vs 2.3%). In Tier 3 regions the rate is **6×** that of Tier 1 (17.0% vs 2.8%).
* **"Blinding" the model does not fix this.** Gender, age and region can be reconstructed from the remaining features
  (proxy AUC 0.90, 0.96 and 1.00). With the sensitive fields removed, the age disparity got *worse* (0.79).
* **A fix exists at low cost.** Re-weighting the training data raises the age ratio to **0.92** and cuts the
  wrongful-rejection gap from 16.2 to 5.5 percentage points, for a **1.4% rise in expected cost**.
* **Every denial can now be explained.** SHAP-based reason codes, counterfactual recourse and an automated Adverse
  Action Notice are in place. Borderline denials can usually be turned into approvals with a slightly longer term or a
  smaller loan.

## 2. Methodology

**Data & features.** `application_train` (122 columns) is joined with aggregates of `bureau.csv` (other-lender
credits, active debt, utilisation, overdue amounts). One function, `engineer()`, derives domain ratios: credit/income,
annuity/income, loan term, goods/credit, the mean of the external bureau scores, and bureau utilisation. The same function
is reused when we recompute counterfactuals, so the derived ratios stay consistent. The `DAYS_EMPLOYED = 365243`
sentinel is turned into a missing value plus a flag, and missing categories are kept as their own level.
The data is split 60/20/20 with stratification: the validation slice is used for early stopping, threshold tuning and
fairness post-processing, and the test slice is used only for reporting.

**Models.** We compared logistic regression (median imputation, one-hot encoding, `class_weight="balanced"`) with
LightGBM (native missing-value handling, `scale_pos_weight` ≈ 11.4), once with **one-hot** and once with **5-fold
cross-fitted target encoding**. Class weighting distorts the predicted probabilities, so the reject threshold is chosen
by **minimising the 5:1 business cost on the validation set** rather than fixed at 0.5.

| Model (test set) | ROC-AUC | PR-AUC | Accuracy | Defaults caught | Approval rate | Cost / 1,000 apps |
|---|---|---|---|---|---|---|
| Approve everyone | – | – | **0.919** | 0% | 100% | 403.6 |
| Logistic Regression (OHE) | 0.759 | 0.241 | 0.856 | 39.1% | 87.3% | 340.8 |
| LightGBM (OHE) | **0.776** | 0.266 | 0.857 | 41.8% | 87.1% | 330.8 |
| **LightGBM (Target Enc.), threshold 0.675** | **0.776** | **0.266** | 0.864 | 40.4% | 87.9% | **328.5** |
| Same model, naive threshold 0.5 | 0.776 | 0.266 | 0.737 | 66.5% | 71.0% | 371.4 |

PR-AUC is about 3.3× the no-skill baseline of 0.081. The two encodings perform the same. We chose **target
encoding for production** because it keeps one column per original variable. That gives SHAP explanations an
adverse-action notice can use directly ("employer sector") rather than fragments like "ORGANIZATION_TYPE_Business
Entity Type 3".

![ROC, Precision-Recall and business-cost curves (test set).](figures/A1_roc_pr_cost_curves.png){width=100%}

## 3. Fairness audit

**Protected attributes.** The data has no race field, so we audited **gender** (`CODE_GENDER`), **age group**
(<30 / 30-44 / 45-59 / 60+), **region tier** (`REGION_RATING_CLIENT`, a proxy for redlining of low-income postal regions),
**employment type** (non-traditional / self-employed borrowers) and **housing type**. The favourable outcome is
*approval*. **DIR** is a group's approval rate divided by the approval rate of the most-approved group. For
**Equalized Odds** we report TPR (share of defaulters rejected) and FPR (share of good clients wrongly rejected).

| Attribute | Most-approved | Least-approved | **Min DIR** | TPR gap | **FPR gap** (wrongful rejection) | Live DIR* |
|---|---|---|---|---|---|---|
| Gender | F (90.6%) | M (82.8%) | 0.913 | 12.3 pp | 6.4 pp | 0.908 |
| **Age group** | 60+ (97.1%) | **<30 (77.7%)** | **0.800** | 35.8 pp | **16.2 pp** | **0.789** |
| **Region tier** | Tier 1 (96.4%) | **Tier 3 (79.0%)** | **0.820** | 32.7 pp | **14.2 pp** | 0.825 |
| Employment | Pensioner (96.0%) | Self-employed / non-trad. (82.0%) | 0.855 | 27.9 pp | 11.4 pp | 0.873 |
| Housing | Office apt. (92.0%) | Rented (77.7%) | 0.845 | – | 10.9 pp | 0.833 |

\*Live DIR: the same ratio computed on the 48,744 unlabelled `application_test` applicants. It needs no repayment
outcome, so it can be monitored daily.

**Is the gap justified by risk?** Part of it is: observed default rates are 11.5% for under-30s vs 4.8% for over-60s,
and 11.2% in Tier 3 vs 4.9% in Tier 1. But the model does not over-correct for that risk. Among *approved* applicants,
under-30s still default at 7.1% vs 4.2% for over-60s. So the model fails equalized odds *and* predictive parity at
the same time. When base rates differ, no model can satisfy both (Chouldechova / Kleinberg impossibility result). The
Board therefore has to choose which notion of fairness the bank will be held to.

**Proxy discrimination & redlining.** We trained classifiers to predict each protected attribute from the model's
*non-sensitive* inputs:

* **Gender** is recoverable with AUC **0.90**, mainly via `OCCUPATION_TYPE` (Cramér's V with gender 0.36),
  `FLAG_OWN_CAR` / `OWN_CAR_AGE` (0.35) and `ORGANIZATION_TYPE`.
* **Age (<30)** is recoverable with AUC **0.96** via ID-document re-issue date, employment length and registration date.
* **Region tier** is recoverable with AUC **1.00** from `REGION_POPULATION_RELATIVE` alone (91% of gain).
  That feature *is* the region code in another form, so it is a **direct redlining channel**.
* `CODE_GENDER` is the model's **6th most important feature** (3.2% of total SHAP attribution), so the current model
  uses sex directly. Age features account for 2.4% and region-rating features for 1.2%.
* **Unaware model** (gender, age and region-rating inputs removed): AUC fell only to 0.772 and cost rose 1.5%. The
  gender and region gaps narrowed (DIR 0.935 and 0.856), but the **age gap widened (0.791)** because the proxies carry
  the signal anyway. Blinding the model is not a sufficient remedy.

**Mitigation and the profitability-fairness trade-off (age, the worst-affected attribute).**

| Policy | Cost / 1,000 | Δ cost | Min DIR (age) | FPR gap | TPR gap |
|---|---|---|---|---|---|
| Baseline | 328.5 | – | 0.800 | 16.2 pp | 35.8 pp |
| Unaware (drop sensitive inputs) | 333.5 | +1.5% | 0.791 | 17.1 pp | 38.5 pp |
| **Reweighing (Kamiran-Calders), in training** | 333.0 | **+1.4%** | **0.922** | **5.5 pp** | **15.5 pp** |
| Group-specific thresholds, cheapest compliant (d=0.81) | 328.3 | −0.1% | 0.828 | 13.7 pp | 32.2 pp |
| Group-specific thresholds, DIR ≈ 0.92 (d=0.92) | 335.6 | +2.2% | 0.920 | 6.0 pp | 19.9 pp |
| Group-specific thresholds, full parity (d=1.0) | 368.6 | +12.2% | 0.993 | 1.0 pp | 6.5 pp |

![Trade-off curve: business cost vs. minimum age-group DIR. Blue: group-specific thresholds. Orange: single global threshold.](figures/B2_tradeoff_curve.png){width=72%}

The curve is almost flat up to a DIR of about 0.90 (+1.2% cost). It then rises steeply: the last 10 points of parity
cost about 11% more. At the same DIR of 0.92, reweighing is cheaper than group thresholds (+1.4% vs +2.2%) and has a
smaller FPR gap, so it gives the better trade-off. Unlike
group-specific thresholds, it also does **not use age at the moment of decision**, which avoids explicit disparate
treatment.

## 4. Explainability (SHAP), recourse and adverse action

![Global SHAP beeswarm (top 20). Positive values push towards rejection.](figures/C1_shap_beeswarm.png){width=48%}

**Global drivers.** The external bureau scores dominate (`EXT_SOURCE_MEAN` mean |SHAP| 0.41, more than 2.5× any other
feature). Next come loan structure (term in months, goods-to-credit ratio, instalment), car ownership/age, `CODE_GENDER`,
education, bureau utilisation and number of active credits, and employment length. Lower bureau scores, shorter
employment, higher utilisation and more active credits all raise predicted risk, which is economically sensible. The
sensitive and proxy features (`CODE_GENDER`, `OWN_CAR_AGE`, `OCCUPATION_TYPE`) appearing in the top 20 is the
governance concern. **Local explanations:** we produced waterfall plots for three borderline applicants (scores within
±0.02 of the threshold) and for the adverse-action applicant (`figures/C4_*`, `C5_*`).

**Counterfactual recourse.** For rejected applicants we searched for the cheapest combination of **actionable,
non-sensitive** changes that flips the decision: a smaller loan (down to 20%), a longer term (instalment down to 60%) and
paying down existing debt. Gender, age, region, family status and bureau scores were held fixed.

| Rejected group (10 each) | Flip rate | Typical minimal change |
|---|---|---|
| Borderline denials | **100%** | ~10% lower instalment via a longer term, or a ~10% smaller loan |
| Median denial | **90%** | ~10% smaller loan plus a longer term; a loan cut *alone* would need to go to ~35% of the request |
| Highest-risk denials | **0%** | No feasible change; the decision is driven by frozen factors (bureau scores, employment history) |

**Adverse Action Notice.** For each denial, the notice lists the top three *positive* SHAP contributors after filtering
out prohibited bases (sex, age, marital/family status, region), each with a plain-language reason and a suggested
action, plus the counterfactual counter-offer. Example (applicant from the test set, abridged; the full text is in
`results/C_adverse_action_notice.txt`):

> **Applicant 185433, Revolving loan of 135,000: DECLINED** (model score 0.699 vs threshold 0.675).
> Principal reasons: **(1)** Credit score from external credit bureau(s) is low. *Action: keep existing credit
> payments on time.* **(2)** High utilisation of existing credit lines. *Action: pay down existing balances.*
> **(3)** Loan term structure (amount vs. instalment) indicates elevated risk. *Action: adjust the repayment term.*
> All bureau-score features map to a single reason, so the notice never cites the same factor twice. **Counter-offer:** the same amount over a longer term
> (instalment at 90% of the current figure) would likely be approved. The notice also confirms that the decision was not
> based on sex, age, marital/family status or region, and explains the right to human review and to a free copy of the
> bureau report.

## 5. Recommendations to the Board

1. **Approve the cost-tuned LightGBM (target encoding) with threshold 0.675, and stop using accuracy or a 0.5 cut-off
   as KPIs.** Report PR-AUC and cost per 1,000 applications instead.
2. **Remove `CODE_GENDER` as a model input immediately.** It is a prohibited basis and the 6th-ranked driver. Retain sex,
   age and region **only in a segregated audit store** for fairness testing.
3. **Retrain with age reweighing** (+1.4% cost, age DIR 0.80 → 0.92, wrongful-rejection gap 16 → 5.5 pp). Prefer it to
   group-specific thresholds, which apply age explicitly at decision time and carry disparate-treatment risk.
4. **Treat `REGION_POPULATION_RELATIVE` and the region ratings as redlining risks.** Either document a business-necessity
   justification and a less-discriminatory-alternative search, or remove them. Tier 3 should carry an explicit DIR floor
   of 0.85.
5. **Monitor fairness continuously.** Compute DIR daily on incoming applications (no labels needed). Alert at 0.85 and
   escalate at 0.80. The under-30 group is **already at 0.79 on live applicants**. Report Equalized Odds quarterly, once
   repayment outcomes mature.
6. **Turn borderline denials into counter-offers.** Every borderline denial we tested could be flipped by a modest
   term or amount change. Offering that alternative is good for the customer and for revenue.
7. **Make the SHAP-based Adverse Action Notice the standard**, with a prohibited-basis filter, a human-review route
   within 60 days, and model-risk validation (SR 11-7 style) before each release.

**Limitations.** (i) Labels exist only for *previously approved* loans, so reject inference is outside the scope of this
audit. (ii) The data has no race or ethnicity field. Gender, age and region are the only protected proxies available.
(iii) The 5:1 cost ratio is an assumption. Results should be re-run with the bank's actual loss-given-default and margin.
(iv) Some jurisdictions allow age in empirically sound scoring systems as long as older applicants are not disfavoured.
Legal counsel should confirm which fairness criterion the bank adopts.
