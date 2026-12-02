<p align="center">
  <img src="assets/header.svg" alt="Algorithmic Fairness & Credit Risk Audit" width="100%"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/LightGBM-4.7-2E8B57" alt="LightGBM"/>
  <img src="https://img.shields.io/badge/SHAP-0.54-FF4B4B" alt="SHAP"/>
  <img src="https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn"/>
  <img src="https://img.shields.io/badge/Notebook-runs%20end--to--end-success" alt="Runs end to end"/>
</p>

| | |
|---|---|
| 👤 **Name** | Ashutosh Kumar Singh |
| 🆔 **Enrollment No.** | 92301733016 |
| 📘 **Subject** | Advance Machine Learning (AML) |
| 📝 **Assignment** | Case Study Analysis 1: Algorithmic Fairness & Risk Assessment in High-Stakes Financial Lending |
| 📊 **Dataset** | [Home Credit Default Risk (Kaggle)](https://www.kaggle.com/competitions/home-credit-default-risk) |

---

## 📌 Deliverables

| File | What it is |
|---|---|
| 📓 [`hc_fairness_audit.ipynb`](hc_fairness_audit.ipynb) | **Main notebook.** Already executed, with every output and plot inline. Covers Parts A, B and C. |
| 🐍 [`hc_fairness_audit.py`](hc_fairness_audit.py) | The same pipeline as a plain Python script (percent-format cells) |
| 📄 [`report.pdf`](report.pdf) / [`report.md`](report.md) | **Analytical report (4 pages)** for the bank's Board of Directors |
| 🖼️ [`figures/`](figures) | All plots: ROC/PR/cost curves, fairness charts, trade-off curve, SHAP |
| 📁 [`results/`](results) | Metric tables (CSV), `metrics.json`, counterfactuals, Adverse Action Notice, test-set predictions |

<p align="center"><img src="assets/pipeline.svg" alt="Pipeline" width="100%"/></p>

---

## 🏆 Key Results (held-out test set of 61,503 applicants)

<details open>
<summary><b>Part A: Evaluation & Baseline Modelling</b></summary>

| Model | ROC-AUC | PR-AUC | Accuracy | Defaults caught | Cost / 1,000 apps |
|---|---|---|---|---|---|
| Approve everyone | – | – | **0.919** 😬 | 0% | 403.6 |
| Logistic Regression (One-Hot) | 0.759 | 0.241 | 0.856 | 39.1% | 340.8 |
| LightGBM (One-Hot) | 0.776 | 0.266 | 0.857 | 41.8% | 330.8 |
| ✅ **LightGBM (Target Encoding), cost-tuned threshold 0.675** | **0.776** | **0.266** | 0.864 | 40.4% | **328.5** |
| Same model, naive threshold 0.5 | 0.776 | 0.266 | 0.737 | 66.5% | 371.4 |

* Accuracy is misleading here: approving everyone is the *most accurate* policy and also the **most expensive**.
* Cost matrix: a **False Negative** (defaulter approved) costs **5×** a **False Positive** (good client rejected).
  Tuning the threshold for this cost cuts expected losses by **18.6%** versus approve-all.
* Class imbalance (8.07% defaults) is handled with `class_weight="balanced"` and `scale_pos_weight`.
  Categorical features are compared under **One-Hot** and **cross-fitted Target Encoding**.
</details>

<details open>
<summary><b>Part B: Fairness Audit</b></summary>

| Attribute | Least-approved group | Disparate Impact Ratio | FPR gap (wrongful rejection) |
|---|---|---|---|
| Gender | M | 0.913 ✅ | 6.4 pp |
| **Age group** | **< 30** | **0.800** ⚠️ (0.789 on live applicants ❌) | **16.2 pp** |
| **Region tier** | **Tier 3** | **0.820** ⚠️ | **14.2 pp** |
| Employment type | Self-employed / non-traditional | 0.855 | 11.4 pp |
| Housing | Rented | 0.845 | 10.9 pp |

* **Proxy discrimination.** Gender, age and region can be predicted from the *other* features with AUC
  **0.90 / 0.96 / 1.00**. `REGION_POPULATION_RELATIVE` alone recreates the region tier, which is a redlining channel.
* **Fairness through unawareness fails.** With the sensitive features removed, the age DIR gets *worse* (0.791).
* **Mitigation.** Reweighing (Kamiran-Calders) raises the age DIR from **0.80 to 0.92** and cuts the FPR gap from
  16.2 to 5.5 pp, for only **+1.4%** business cost.

<p align="center"><img src="assets/tradeoff.gif" alt="Animated profitability vs fairness trade-off" width="80%"/></p>
</details>

<details open>
<summary><b>Part C: Explainable AI</b></summary>

* **Global SHAP:** external bureau scores dominate, followed by loan structure (term, goods/credit ratio), car
  ownership, `CODE_GENDER` (6th, so the model uses sex directly), education and bureau utilisation.
* **Local SHAP:** waterfall plots for borderline applicants (scores within ±0.02 of the threshold).
* **Counterfactuals:** the minimum actionable change (smaller loan, longer term, debt paydown) flips **100%** of borderline
  denials, **90%** of median denials and **0%** of the highest-risk denials.
* **Adverse Action Notice:** the top 3 actionable SHAP reasons, with prohibited bases (sex, age, family, region) filtered
  out, plus a counter-offer → [`results/C_adverse_action_notice.txt`](results/C_adverse_action_notice.txt)

<p align="center">
  <img src="figures/C1_shap_beeswarm.png" alt="SHAP beeswarm" width="48%"/>
  <img src="figures/C5_waterfall_adverse_action.png" alt="SHAP waterfall" width="48%"/>
</p>
</details>

---

## 🖼️ Gallery

<p align="center">
  <img src="figures/A1_roc_pr_cost_curves.png" alt="ROC, PR and cost curves" width="100%"/>
  <img src="figures/B1_dir_equalized_odds.png" alt="DIR and Equalized Odds" width="100%"/>
</p>

---

## 🚀 How to Run

```bash
# 1. Install dependencies (Python 3.12)
pip install -r requirements.txt

# 2. Download the data (accept the competition rules on Kaggle first)
kaggle competitions download -c home-credit-default-risk -f application_train.csv -p data
kaggle competitions download -c home-credit-default-risk -f application_test.csv  -p data
kaggle competitions download -c home-credit-default-risk -f bureau.csv            -p data

# 3. Run the whole pipeline (~12 minutes)
jupyter nbconvert --to notebook --execute --inplace hc_fairness_audit.ipynb
```

> The raw Kaggle data is **not** included in this repository, because the competition rules prohibit redistributing it.
> Zipped or unzipped CSVs both work in `data/`.

## 📂 Repository Structure

```
├── hc_fairness_audit.ipynb   # executed notebook (main deliverable)
├── hc_fairness_audit.py      # same code as a script
├── report.pdf / report.md    # 4-page board report
├── figures/                  # all generated plots
├── results/                  # CSV tables, metrics.json, notice, predictions
├── assets/                   # README animations
└── requirements.txt
```

<p align="center">
  <img src="https://img.shields.io/badge/Made%20for-Advance%20Machine%20Learning-0b3d63" alt="AML"/>
</p>
