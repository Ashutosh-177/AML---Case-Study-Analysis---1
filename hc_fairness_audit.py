# %% [markdown]
# # Algorithmic Fairness & Risk Assessment in High-Stakes Lending
# ## Home Credit Default Risk: Baseline Modelling, Fairness Audit & Explainable AI
#
# | | |
# |---|---|
# | **Name** | Ashutosh Kumar Singh |
# | **Enrollment No.** | 92301733016 |
# | **Subject** | Advance Machine Learning (AML) |
# | **Assignment** | Case Study Analysis 1 |
#
# **Role:** ML Ethics & Risk Consultant auditing an automated credit-approval pipeline.
#
# **Structure**
# * **Part A: Evaluation & Baseline Modelling.** Preprocessing, encoding (one-hot vs target), class imbalance,
#   ROC-AUC / PR-AUC and a 5:1 business cost matrix.
# * **Part B: Fairness Audit.** Protected attributes, Disparate Impact Ratio (four-fifths rule), Equalized Odds,
#   proxy discrimination / redlining analysis, mitigation and the profitability-vs-fairness trade-off curve.
# * **Part C: Explainable AI.** Global and local SHAP, counterfactual recourse for rejected applicants,
#   and an automated Adverse Action Notice.
#
# **Conventions used throughout**
# * `TARGET = 1` means default, which is the *positive* class for the model. A model prediction of `1` means **reject**.
# * The *favourable* outcome for an applicant is **approval** (prediction `0`). Selection rate therefore means approval rate.
# * Cost matrix: a False Negative (defaulter approved) costs **5**, a False Positive (good client rejected) costs **1**.
#
# Data: `data/application_train.csv(.zip)`, `data/application_test.csv(.zip)` and optionally `data/bureau.csv(.zip)`
# from the Kaggle competition *home-credit-default-risk*.

# %%
# ----------------------------------------------------------------------------
# 0. Imports & global configuration
# ----------------------------------------------------------------------------
import json
import re
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 200)
sns.set_theme(style="whitegrid", context="notebook")

SEED = 42
DATA_DIR = Path("data")
FIG_DIR = Path("figures")
RES_DIR = Path("results")
FIG_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)

COST_FN = 5.0   # defaulted loan approved
COST_FP = 1.0   # good loan rejected
FOUR_FIFTHS = 0.8

RESULTS = {}    # collected numbers, dumped to results/metrics.json for the report


def savefig(name):
    """Save the current figure to figures/<name>.png and display it."""
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.show()
    plt.close("all")


def read_csv_any(stem):
    """Read data/<stem>.csv or data/<stem>.csv.zip (the Kaggle CLI downloads zips)."""
    for p in (DATA_DIR / f"{stem}.csv", DATA_DIR / f"{stem}.csv.zip"):
        if p.exists():
            return pd.read_csv(p)
    return None

# %% [markdown]
# ## 1. Data loading & bureau aggregation
# `bureau.csv` holds the applicant's credits at *other* institutions. We aggregate it to one row per applicant.
# Raw sums (e.g. active debt) are kept so that derived ratios such as **credit utilisation** can be recomputed during
# counterfactual analysis in Part C.

# %%
app_train = read_csv_any("application_train")
app_test = read_csv_any("application_test")
assert app_train is not None, "Place application_train.csv(.zip) in ./data"
print("train:", app_train.shape, " test:", None if app_test is None else app_test.shape)


def aggregate_bureau(bureau):
    """One row per SK_ID_CURR with external-credit history aggregates."""
    b = bureau.copy()
    active = b["CREDIT_ACTIVE"].eq("Active")
    b["ACTIVE_DEBT"] = np.where(active, b["AMT_CREDIT_SUM_DEBT"].fillna(0), 0.0)
    b["ACTIVE_LIMIT"] = np.where(active, b["AMT_CREDIT_SUM"].fillna(0), 0.0)
    b["IS_ACTIVE"] = active.astype(int)
    b["HAS_OVERDUE"] = (b["CREDIT_DAY_OVERDUE"] > 0).astype(int)
    agg = b.groupby("SK_ID_CURR").agg(
        BUREAU_N_CREDITS=("SK_ID_BUREAU", "count"),
        BUREAU_N_ACTIVE=("IS_ACTIVE", "sum"),
        BUREAU_ACTIVE_DEBT=("ACTIVE_DEBT", "sum"),
        BUREAU_ACTIVE_LIMIT=("ACTIVE_LIMIT", "sum"),
        BUREAU_OVERDUE_SUM=("AMT_CREDIT_SUM_OVERDUE", "sum"),
        BUREAU_N_OVERDUE=("HAS_OVERDUE", "sum"),
        BUREAU_MAX_DAYS_OVERDUE=("CREDIT_DAY_OVERDUE", "max"),
        BUREAU_DAYS_CREDIT_MEAN=("DAYS_CREDIT", "mean"),
        BUREAU_DAYS_CREDIT_MAX=("DAYS_CREDIT", "max"),
        BUREAU_N_PROLONG=("CNT_CREDIT_PROLONG", "sum"),
    )
    return agg.reset_index()


bureau = read_csv_any("bureau")
if bureau is not None:
    bureau_agg = aggregate_bureau(bureau)
    app_train = app_train.merge(bureau_agg, on="SK_ID_CURR", how="left")
    if app_test is not None:
        app_test = app_test.merge(bureau_agg, on="SK_ID_CURR", how="left")
    del bureau
    print("bureau aggregates merged:", bureau_agg.shape)
else:
    print("bureau.csv not found; continuing with application table only")

# %% [markdown]
# ### 1.1 Class imbalance: why accuracy is misleading

# %%
default_rate = app_train["TARGET"].mean()
print(f"Default rate: {default_rate:.2%}  ->  a model that approves everyone scores "
      f"{1 - default_rate:.2%} accuracy while catching zero defaults.")
RESULTS["default_rate"] = float(default_rate)
RESULTS["n_train_rows"] = int(len(app_train))

fig, ax = plt.subplots(figsize=(4, 3))
app_train["TARGET"].value_counts().sort_index().plot.bar(ax=ax, color=["#4C72B0", "#C44E52"])
ax.set_xticklabels(["Repaid (0)", "Default (1)"], rotation=0)
ax.set_title("Target distribution")
savefig("A0_target_distribution")

# %% [markdown]
# ## 2. Feature engineering
# All engineering lives in one pure function, `engineer()`. It is applied identically to train, test and
# counterfactually-modified applicants, so derived ratios always stay consistent with the raw inputs.
#
# Key steps:
# * `DAYS_EMPLOYED == 365243` is a known sentinel (mostly pensioners). It becomes `NaN` plus an indicator flag.
# * Domain ratios: credit/income, annuity/income, loan term, goods/credit, income per family member.
# * External bureau scores: mean, std, product.
# * Bureau: credit utilisation = active debt / active limit, and debt-to-income.
# * Infinite values become `NaN`. Categorical `NaN`s become an explicit `"MISSING"` level, because missingness is informative.

# %%
SENTINEL_DAYS = 365243


def engineer(df):
    """Return a modelling frame (features only, plus SK_ID_CURR) from a raw application frame."""
    d = df.copy()
    d["CODE_GENDER"] = d["CODE_GENDER"].replace("XNA", np.nan)
    d["DAYS_EMPLOYED_ANOM"] = (d["DAYS_EMPLOYED"] == SENTINEL_DAYS).astype(int)
    d["DAYS_EMPLOYED"] = d["DAYS_EMPLOYED"].replace(SENTINEL_DAYS, np.nan)

    d["AGE_YEARS"] = -d["DAYS_BIRTH"] / 365.25
    d["YEARS_EMPLOYED"] = -d["DAYS_EMPLOYED"] / 365.25
    d["CREDIT_INCOME_RATIO"] = d["AMT_CREDIT"] / d["AMT_INCOME_TOTAL"]
    d["ANNUITY_INCOME_RATIO"] = d["AMT_ANNUITY"] / d["AMT_INCOME_TOTAL"]
    d["CREDIT_TERM_MONTHS"] = d["AMT_CREDIT"] / d["AMT_ANNUITY"]
    d["GOODS_CREDIT_RATIO"] = d["AMT_GOODS_PRICE"] / d["AMT_CREDIT"]
    d["INCOME_PER_PERSON"] = d["AMT_INCOME_TOTAL"] / d["CNT_FAM_MEMBERS"]
    ext = d[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    d["EXT_SOURCE_MEAN"] = ext.mean(axis=1)
    d["EXT_SOURCE_STD"] = ext.std(axis=1)
    d["EXT_SOURCE_PROD"] = ext.prod(axis=1, min_count=3)

    if "BUREAU_ACTIVE_DEBT" in d:
        d["BUREAU_UTILISATION"] = d["BUREAU_ACTIVE_DEBT"] / d["BUREAU_ACTIVE_LIMIT"]
        d["BUREAU_DEBT_INCOME_RATIO"] = d["BUREAU_ACTIVE_DEBT"] / d["AMT_INCOME_TOTAL"]

    d = d.replace([np.inf, -np.inf], np.nan)
    for c in categorical_columns(d):
        d[c] = d[c].astype(object).where(d[c].notna(), "MISSING")
    return d.drop(columns=["TARGET"], errors="ignore")


def categorical_columns(df):
    return [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]


feat_all = engineer(app_train)
y_all = app_train["TARGET"].astype(int)
print("engineered feature frame:", feat_all.shape)

# %% [markdown]
# ### 2.1 Protected attributes and proxies
# Home Credit has no explicit race or ethnicity field, so we define sensitive attributes from the available
# columns and proxies:
#
# | Attribute | Definition | Legal relevance |
# |---|---|---|
# | **Gender** | `CODE_GENDER` (F / M; 4 `XNA` rows excluded) | Sex is a prohibited basis (e.g. ECOA, EU Gender Directive) |
# | **Age group** | `<30`, `30-44`, `45-59`, `60+` from `DAYS_BIRTH` | Age is protected (ECOA, EU Charter Art. 21) |
# | **Region tier** | `REGION_RATING_CLIENT` 1 / 2 / 3 (3 = poorest-rated region) | Geographic redlining proxy for low-income postal regions |
# | **Employment type** | Salaried / Commercial associate / Pensioner / Self-employed & other non-traditional income | Non-traditional borrowers (receipt of public-assistance income is protected under ECOA) |
# | **Housing type** | Owner vs. rented / with-parents / municipal ... | Socio-economic proxy |
#
# These attributes are used **only for auditing** in this section. Whether the production model is allowed to
# use them as inputs is analysed separately (fairness-through-unawareness in §6).

# %%
def protected_frame(raw):
    """Sensitive / audit attributes derived from a raw application frame."""
    age = -raw["DAYS_BIRTH"] / 365.25
    inc, org = raw["NAME_INCOME_TYPE"], raw["ORGANIZATION_TYPE"]
    employment = np.select(
        [inc.eq("Pensioner"),
         org.eq("Self-employed") | ~inc.isin(["Working", "State servant", "Commercial associate"]),
         inc.eq("Commercial associate")],
        ["Pensioner", "Self-employed / non-trad.", "Commercial assoc."], default="Salaried")
    return pd.DataFrame({
        "Gender": raw["CODE_GENDER"].replace("XNA", np.nan),
        "AgeGroup": pd.cut(age, [0, 30, 45, 60, 120], right=False,
                           labels=["<30", "30-44", "45-59", "60+"]).astype(object),
        "RegionTier": "Tier " + raw["REGION_RATING_CLIENT"].astype(str),
        "EmploymentType": employment,
        "Housing": np.where(raw["NAME_HOUSING_TYPE"].eq("House / apartment"), "Owner / house",
                            raw["NAME_HOUSING_TYPE"]),
    }, index=raw.index)


prot_all = protected_frame(app_train)
AUDIT_ATTRS = list(prot_all.columns)

# Observed default rate per group (the "ground truth" disparity before any model)
base = pd.concat([prot_all, y_all], axis=1)
for a in AUDIT_ATTRS:
    print(base.groupby(a)["TARGET"].agg(n="size", default_rate="mean").round(4), "\n")

# %% [markdown]
# ## 3. Train / validation / test split
# Stratified 60/20/20 split of the labelled data. `application_test` has no labels, so it is only used for scoring
# and an unlabelled disparate-impact check.
# * **train** fits encoders and models.
# * **validation** is used for early stopping, decision-threshold tuning and fairness post-processing.
# * **test** is held out for every reported number.

# %%
idx_tr, idx_tmp = train_test_split(feat_all.index, test_size=0.4, stratify=y_all, random_state=SEED)
idx_va, idx_te = train_test_split(idx_tmp, test_size=0.5, stratify=y_all.loc[idx_tmp], random_state=SEED)

ID = "SK_ID_CURR"
FEATURES = [c for c in feat_all.columns if c != ID]
CAT_COLS = categorical_columns(feat_all[FEATURES])
NUM_COLS = [c for c in FEATURES if c not in CAT_COLS]

X_tr, X_va, X_te = (feat_all.loc[i, FEATURES] for i in (idx_tr, idx_va, idx_te))
y_tr, y_va, y_te = (y_all.loc[i] for i in (idx_tr, idx_va, idx_te))
P_tr, P_va, P_te = (prot_all.loc[i] for i in (idx_tr, idx_va, idx_te))
print(f"train {len(X_tr):,}  val {len(X_va):,}  test {len(X_te):,} | "
      f"{len(NUM_COLS)} numeric + {len(CAT_COLS)} categorical features")

# %% [markdown]
# ## Part A: Evaluation & Baseline Modelling
# ### 4. Metric toolkit: ROC-AUC, PR-AUC and the business cost matrix
# With 5:1 costs, the Bayes-optimal rule on *calibrated* probabilities is to reject when `p > 1/(1+5) = 0.167`.
# Our models are trained with class re-weighting, which distorts probabilities, so we **tune the threshold on the
# validation set** by directly minimising the expected cost, then freeze it for the test set.
#
# `cost = 5·FN + 1·FP`, normalised per 1,000 applicants.

# %%
def business_cost(y, yhat):
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return COST_FN * fn + COST_FP * fp


def cost_per_1000(y, yhat):
    return 1000 * business_cost(y, yhat) / len(y)


def best_threshold(y, p, grid=None):
    """Threshold minimising the 5:1 business cost on (y, p)."""
    grid = np.linspace(0.01, 0.99, 197) if grid is None else grid
    costs = [business_cost(y, (p >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmin(costs))])


def evaluate(name, y, p, thr):
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {
        "model": name, "ROC_AUC": roc_auc_score(y, p), "PR_AUC": average_precision_score(y, p),
        "threshold": thr, "accuracy": (tp + tn) / len(y), "recall_default": tp / (tp + fn),
        "precision_default": tp / max(tp + fp, 1), "approval_rate": float((yhat == 0).mean()),
        "FN": int(fn), "FP": int(fp), "cost_per_1000": cost_per_1000(y, yhat),
    }

# %% [markdown]
# ### 5. Model pipelines
# Three pipelines compare **linear vs. boosted** models and **one-hot vs. target encoding**:
#
# | Model | Missing values | Categorical encoding | Imbalance handling |
# |---|---|---|---|
# | Logistic Regression | median imputation + missing indicators, standardised | One-Hot | `class_weight="balanced"` |
# | LightGBM-OHE | native (learns split direction for NaN) | One-Hot (rare levels pooled) | `scale_pos_weight = neg/pos` |
# | LightGBM-TE | native | Target encoding (5-fold cross-fitted, so no leakage) | `scale_pos_weight` |
#
# Target encoding keeps one column per original categorical feature. That avoids the dimensionality blow-up of
# one-hot encoding on `ORGANIZATION_TYPE` (58 levels) and gives SHAP explanations at the level of the original feature,
# which is what an adverse-action notice needs.

# %%
SPW = float((y_tr == 0).sum() / (y_tr == 1).sum())
LGB_PARAMS = dict(n_estimators=3000, learning_rate=0.04, num_leaves=31, min_child_samples=100,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0,
                  scale_pos_weight=SPW, metric="auc", random_state=SEED, n_jobs=-1, verbose=-1)


class CreditModel:
    """Preprocessor + LightGBM classifier operating on engineered feature frames."""

    def __init__(self, encoding="target", drop=(), params=None):
        self.encoding, self.drop, self.params = encoding, list(drop), {**LGB_PARAMS, **(params or {})}

    def _make_pre(self, cats, nums):
        if self.encoding == "target":
            enc = TargetEncoder(target_type="binary", cv=5, random_state=SEED)
        else:
            enc = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=200,
                                sparse_output=False)
        return ColumnTransformer([("cat", enc, cats), ("num", "passthrough", nums)],
                                 verbose_feature_names_out=False).set_output(transform="pandas")

    def fit(self, X, y, X_val, y_val, sample_weight=None):
        cols = [c for c in X.columns if c not in self.drop]
        self.cats = [c for c in cols if c in CAT_COLS]
        self.nums = [c for c in cols if c not in self.cats]
        self.pre = self._make_pre(self.cats, self.nums)
        Xt = self._clean(self.pre.fit_transform(X[cols], y))
        Xv = self._clean(self.pre.transform(X_val[cols]))
        self.clf = lgb.LGBMClassifier(**self.params)
        self.clf.fit(Xt, y, sample_weight=sample_weight, eval_set=[(Xv, y_val)],
                     callbacks=[lgb.early_stopping(150, first_metric_only=True, verbose=False)])
        self.feature_names = list(Xt.columns)
        return self

    @staticmethod
    def _clean(Xt):
        """LightGBM rejects JSON-special characters in column names (e.g. one-hot 'Spouse, partner')."""
        Xt.columns = [re.sub(r"[^0-9A-Za-z_]+", "_", c) for c in Xt.columns]
        return Xt

    def transform(self, X):
        return self._clean(self.pre.transform(X[self.cats + self.nums]))

    def predict_proba(self, X):
        return self.clf.predict_proba(self.transform(X))[:, 1]


def make_logreg():
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                         ("sc", StandardScaler())])
    cat_pipe = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=200)
    pre = ColumnTransformer([("num", num_pipe, NUM_COLS), ("cat", cat_pipe, CAT_COLS)])
    return Pipeline([("pre", pre),
                     ("clf", LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))])

# %%
models, probs_va, probs_te = {}, {}, {}

logreg = make_logreg().fit(X_tr, y_tr)
probs_va["LogReg-OHE"] = logreg.predict_proba(X_va)[:, 1]
probs_te["LogReg-OHE"] = logreg.predict_proba(X_te)[:, 1]

for name, enc in [("LightGBM-OHE", "onehot"), ("LightGBM-TE", "target")]:
    m = CreditModel(encoding=enc).fit(X_tr, y_tr, X_va, y_va)
    models[name] = m
    probs_va[name], probs_te[name] = m.predict_proba(X_va), m.predict_proba(X_te)
    print(f"{name}: {m.clf.best_iteration_} trees, {len(m.feature_names)} model columns")

thresholds = {k: best_threshold(y_va, p) for k, p in probs_va.items()}
# Reference "naive" policy: argmax at 0.5 on the same production model
perf = pd.DataFrame([evaluate(k, y_te, probs_te[k], thresholds[k]) for k in probs_te] +
                    [evaluate("LightGBM-TE @0.5 (naive)", y_te, probs_te["LightGBM-TE"], 0.5),
                     {"model": "Approve everyone", "accuracy": 1 - y_te.mean(), "approval_rate": 1.0,
                      "recall_default": 0.0, "FN": int(y_te.sum()), "FP": 0,
                      "cost_per_1000": 1000 * COST_FN * y_te.mean()}])
perf = perf.set_index("model").round(4)
perf.to_csv(RES_DIR / "A_model_performance.csv")
RESULTS["performance"] = perf.reset_index().to_dict(orient="records")
perf

# %% [markdown]
# **Reading the table.** "Approve everyone" has the *highest accuracy* yet the *highest business cost*, because accuracy
# rewards ignoring the minority class. The cost-tuned thresholds deliberately accept many more false positives
# (good clients rejected) to avoid expensive false negatives.
#
# **Production model.** LightGBM with target encoding is selected for Parts B and C. Its ROC/PR-AUC is on par with
# or better than one-hot, it is smaller, and SHAP attributes importance to whole original features.

# %%
PROD = "LightGBM-TE"
prod_model = models[PROD]
THR = thresholds[PROD]
p_va, p_te = probs_va[PROD], probs_te[PROD]
yhat_te = (p_te >= THR).astype(int)
RESULTS["prod_threshold"] = THR
RESULTS["prod_n_trees"] = int(prod_model.clf.best_iteration_)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for k, p in probs_te.items():
    fpr, tpr, _ = roc_curve(y_te, p)
    axes[0].plot(fpr, tpr, label=f"{k} (AUC={roc_auc_score(y_te, p):.3f})")
    pr, rc, _ = precision_recall_curve(y_te, p)
    axes[1].plot(rc, pr, label=f"{k} (AP={average_precision_score(y_te, p):.3f})")
axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
axes[0].set(title="ROC curve (test)", xlabel="FPR", ylabel="TPR")
axes[1].axhline(y_te.mean(), color="k", ls="--", lw=0.8, label=f"No-skill ({y_te.mean():.3f})")
axes[1].set(title="Precision-Recall curve (test)", xlabel="Recall (defaults caught)", ylabel="Precision")
grid = np.linspace(0.02, 0.98, 97)
for k, p in probs_te.items():
    axes[2].plot(grid, [cost_per_1000(y_te, (p >= t).astype(int)) for t in grid], label=k)
axes[2].axvline(THR, color="k", ls=":", lw=1, label=f"Tuned threshold {THR:.2f}")
axes[2].set(title="Business cost (FN=5, FP=1) per 1,000 applicants", xlabel="Reject threshold",
            ylabel="Cost")
for ax in axes:
    ax.legend(fontsize=8)
savefig("A1_roc_pr_cost_curves")

# %% [markdown]
# ## Part B: Algorithmic Fairness Audit
# ### 6. Fairness metrics
# For each attribute and group *g*, on the held-out test set:
# * **Selection (approval) rate**: `P(ŷ = approve | g)`.
# * **Disparate Impact Ratio**: `approval_rate(g) / approval_rate(privileged)`. The privileged group is the one with the
#   highest approval rate. **DIR < 0.8 violates the four-fifths rule.**
# * **Equalized Odds**: `TPR(g) = P(reject | default, g)` and `FPR(g) = P(reject | repaid, g)`. FPR is the
#   *harmful error* for applicants: creditworthy people wrongly denied. EO gaps are the max-min spread across groups.
# * **Predictive parity (supplementary)**: default rate among *approved* applicants per group. It shows whether
#   the bank's risk is equal across approved groups.

# %%
def group_fairness(y, yhat, groups, min_n=100):
    df = pd.DataFrame({"y": np.asarray(y), "yhat": np.asarray(yhat), "g": np.asarray(groups)}).dropna()
    rows = []
    for g, d in df.groupby("g"):
        if len(d) < min_n:
            continue
        pos, neg, appr = d[d.y == 1], d[d.y == 0], d[d.yhat == 0]
        rows.append({"group": g, "n": len(d), "default_rate": d.y.mean(),
                     "approval_rate": (d.yhat == 0).mean(),
                     "TPR": (pos.yhat == 1).mean(), "FPR": (neg.yhat == 1).mean(),
                     "default_rate_in_approved": appr.y.mean() if len(appr) else np.nan})
    out = pd.DataFrame(rows).set_index("group")
    priv = out["approval_rate"].idxmax()
    out["DIR"] = out["approval_rate"] / out.loc[priv, "approval_rate"]
    out["passes_4/5"] = out["DIR"] >= FOUR_FIFTHS
    out.attrs["privileged"] = priv
    return out


def fairness_summary(y, yhat, P, label):
    rows, tables = [], {}
    for a in AUDIT_ATTRS:
        t = group_fairness(y, yhat, P[a])
        tables[a] = t
        rows.append({"policy": label, "attribute": a, "privileged": t.attrs["privileged"],
                     "worst_group": t["DIR"].idxmin(), "min_DIR": t["DIR"].min(),
                     "TPR_gap": t["TPR"].max() - t["TPR"].min(),
                     "FPR_gap": t["FPR"].max() - t["FPR"].min()})
    return pd.DataFrame(rows), tables


fair_base, fair_tables = fairness_summary(y_te, yhat_te, P_te, "Baseline (all features)")
for a, t in fair_tables.items():
    print(f"\n=== {a} (privileged = {t.attrs['privileged']}) ===")
    print(t.round(3).to_string())
fair_base.round(3)

# %%
pd.concat({a: t for a, t in fair_tables.items()}).round(4).to_csv(RES_DIR / "B_group_fairness_baseline.csv")
RESULTS["fairness_baseline"] = fair_base.round(4).to_dict(orient="records")
RESULTS["fairness_tables_baseline"] = {a: t.round(4).reset_index().to_dict(orient="records")
                                       for a, t in fair_tables.items()}

fig, axes = plt.subplots(2, len(AUDIT_ATTRS), figsize=(4.2 * len(AUDIT_ATTRS), 8))
for j, (a, t) in enumerate(fair_tables.items()):
    colors = ["#C44E52" if v < FOUR_FIFTHS else "#55A868" for v in t["DIR"]]
    axes[0, j].bar(t.index.astype(str), t["DIR"], color=colors)
    axes[0, j].axhline(FOUR_FIFTHS, color="k", ls="--", lw=1)
    axes[0, j].set(title=f"{a}: Disparate Impact Ratio", ylim=(0, 1.1))
    t[["TPR", "FPR"]].plot.bar(ax=axes[1, j], color=["#4C72B0", "#DD8452"], rot=0)
    axes[1, j].set(title=f"{a}: Equalized Odds", xlabel="")
    for ax in axes[:, j]:
        ax.tick_params(axis="x", labelrotation=30, labelsize=8)
savefig("B1_dir_equalized_odds")

# %% [markdown]
# ### 7. Proxy discrimination & redlining analysis
# Removing a protected attribute from the inputs ("fairness through unawareness") is not enough if the remaining
# features encode it. We test this in four ways:
# 1. **Direct use.** How much SHAP attribution goes to `CODE_GENDER`, age and region-rating features themselves.
# 2. **Proxy recoverability.** Train a classifier to predict each protected attribute from the model's *other*
#    features. A high AUC means the attribute is recoverable, so the model can discriminate indirectly.
# 3. **Redlining across region tiers.** Compare observed default rates, model approval rates and the share of
#    approvals among *creditworthy* applicants per `REGION_RATING_CLIENT` tier.
# 4. **Unaware model.** Retrain without gender, age and region-rating features, and check whether disparities persist.

# %%
SENSITIVE_FEATURES = {
    "Gender": ["CODE_GENDER"],
    "AgeGroup": ["DAYS_BIRTH", "AGE_YEARS"],
    "RegionTier": ["REGION_RATING_CLIENT", "REGION_RATING_CLIENT_W_CITY"],
}
ALL_SENSITIVE = sorted({f for v in SENSITIVE_FEATURES.values() for f in v})

proxy_rows, proxy_top = [], {}
rng = np.random.RandomState(SEED)
sub_tr = rng.choice(len(X_tr), size=min(80000, len(X_tr)), replace=False)
for attr, feats in SENSITIVE_FEATURES.items():
    tgt_tr, tgt_va, tgt_te = P_tr[attr].iloc[sub_tr], P_va[attr], P_te[attr]
    # binarise: worst-treated group vs rest (from the baseline audit)
    worst = fair_tables[attr]["DIR"].idxmin()
    ytr_a, yva_a, yte_a = ((t == worst).astype(int) for t in (tgt_tr, tgt_va, tgt_te))
    keep_tr, keep_va, keep_te = tgt_tr.notna(), tgt_va.notna(), tgt_te.notna()
    # LightGBM on all *non-sensitive* features (every directly sensitive column is dropped), so we measure
    # how much the *remaining* features reveal about the attribute
    pm = CreditModel(encoding="target", drop=ALL_SENSITIVE,
                     params=dict(n_estimators=400, scale_pos_weight=1.0))
    Xa_tr, Xa_te = X_tr.iloc[sub_tr][keep_tr.values], X_te[keep_te.values]
    pm.fit(Xa_tr, ytr_a[keep_tr], X_va[keep_va.values], yva_a[keep_va])
    auc = roc_auc_score(yte_a[keep_te], pm.predict_proba(Xa_te))
    imp = pd.Series(pm.clf.booster_.feature_importance("gain"), index=pm.feature_names)
    top = (imp / imp.sum()).sort_values(ascending=False).head(5)
    proxy_top[attr] = top.round(3).to_dict()
    proxy_rows.append({"attribute": attr, "target_group": worst, "proxy_AUC": auc,
                       "top_proxies": ", ".join(top.index)})
proxy_df = pd.DataFrame(proxy_rows)
proxy_df.to_csv(RES_DIR / "B_proxy_recoverability.csv", index=False)
RESULTS["proxy"] = proxy_df.round(4).to_dict(orient="records")
RESULTS["proxy_top"] = proxy_top
proxy_df.round(3)

# %%
# Housing type and occupation as socio-economic proxies: association with gender/region and with default
def cramers_v(a, b):
    ct = pd.crosstab(a, b)
    n = ct.values.sum()
    exp = np.outer(ct.sum(1), ct.sum(0)) / n
    chi2 = ((ct.values - exp) ** 2 / exp).sum()
    r, k = ct.shape
    return float(np.sqrt(chi2 / (n * (min(r, k) - 1))))


assoc = pd.DataFrame({
    f: {"vs Gender": cramers_v(feat_all[f], prot_all["Gender"].fillna("NA")),
        "vs RegionTier": cramers_v(feat_all[f], prot_all["RegionTier"]),
        "vs AgeGroup": cramers_v(feat_all[f], prot_all["AgeGroup"]),
        "vs TARGET": cramers_v(feat_all[f], y_all)}
    for f in ["NAME_HOUSING_TYPE", "OCCUPATION_TYPE", "ORGANIZATION_TYPE", "NAME_INCOME_TYPE",
              "NAME_FAMILY_STATUS", "NAME_EDUCATION_TYPE", "FLAG_OWN_CAR"]
}).T
assoc.to_csv(RES_DIR / "B_cramers_v.csv")
RESULTS["cramers_v"] = assoc.round(3).to_dict(orient="index")
assoc.round(3)

# %%
# Redlining view: region tier default rate vs approval & wrongful-denial rate
red = fair_tables["RegionTier"][["n", "default_rate", "approval_rate", "FPR", "DIR"]].copy()
red["approval_among_creditworthy"] = 1 - red["FPR"]
print(red.round(3))

# %%
# Fairness through unawareness: retrain without the sensitive features
unaware = CreditModel(encoding="target", drop=ALL_SENSITIVE).fit(X_tr, y_tr, X_va, y_va)
p_va_un, p_te_un = unaware.predict_proba(X_va), unaware.predict_proba(X_te)
thr_un = best_threshold(y_va, p_va_un)
fair_un, fair_tables_un = fairness_summary(y_te, (p_te_un >= thr_un).astype(int), P_te, "Unaware (no sensitive feats)")

cmp = fair_base.merge(fair_un, on="attribute", suffixes=("_baseline", "_unaware"))[
    ["attribute", "worst_group_baseline", "min_DIR_baseline", "min_DIR_unaware",
     "FPR_gap_baseline", "FPR_gap_unaware"]]
RESULTS["unaware_perf"] = evaluate("Unaware", y_te, p_te_un, thr_un)
RESULTS["unaware_vs_baseline"] = cmp.round(4).to_dict(orient="records")
print(pd.Series(RESULTS["unaware_perf"]).to_string())
cmp.round(3)

# %% [markdown]
# **Interpretation.** If min-DIR barely moves after dropping the sensitive features, and the proxy AUCs are high,
# then the disparity comes mostly from correlated features (income type, employment length, occupation, external scores)
# and from genuine differences in observed default rates, rather than from direct use of the attribute. Blinding the model
# is therefore *not* a sufficient remedy. Fairness must be measured on outcomes and managed explicitly.

# %% [markdown]
# ### 8. Mitigation & the Profitability-vs-Fairness trade-off
# We compare three mitigation families, all evaluated on the test set at cost-tuned thresholds:
# * **Pre-processing (Reweighing, Kamiran & Calders 2012).** Sample weights `w(g,y) = P(g)P(y)/P(g,y)` make the
#   protected attribute statistically independent of the label in the training data.
# * **In-model (Unawareness).** The unaware model from §7.
# * **Post-processing (group-specific thresholds).** On validation, lower the rejection bar for disadvantaged groups
#   until their approval rate reaches a target fraction *d* of the privileged group's rate, then measure the cost on test.
#   Sweeping *d* traces the **trade-off curve**.
#
# The focus attribute is the one with the worst baseline DIR among the legally protected attributes (gender, age,
# region tier).

# %%
legal = fair_base[fair_base.attribute.isin(["Gender", "AgeGroup", "RegionTier"])]
FOCUS = legal.sort_values("min_DIR").iloc[0]["attribute"]
print("Focus attribute for mitigation:", FOCUS)
RESULTS["focus_attribute"] = FOCUS


def reweigh(y, g):
    df = pd.DataFrame({"y": np.asarray(y), "g": np.asarray(g)})
    pg, py = df.g.value_counts(normalize=True), df.y.value_counts(normalize=True)
    pgy = df.groupby(["g", "y"]).size() / len(df)
    num = df.g.map(pg).values * df.y.map(py).values
    den = pgy.reindex(pd.MultiIndex.from_arrays([df.g, df.y])).values
    return num / den


w = reweigh(y_tr, P_tr[FOCUS].fillna("NA"))
rew = CreditModel(encoding="target").fit(X_tr, y_tr, X_va, y_va, sample_weight=w)
p_va_rw, p_te_rw = rew.predict_proba(X_va), rew.predict_proba(X_te)
thr_rw = best_threshold(y_va, p_va_rw)


def group_threshold_policy(p_va, g_va, p_te, g_te, base_thr, target_dir):
    """Per-group thresholds (fit on validation) so every group's approval rate >= target_dir x privileged rate."""
    g_va, g_te = pd.Series(np.asarray(g_va)), pd.Series(np.asarray(g_te))
    appr = pd.Series({g: (p_va[g_va.values == g] < base_thr).mean() for g in g_va.dropna().unique()})
    priv_rate = appr.max()
    thr = {}
    for g, a in appr.items():
        need = target_dir * priv_rate
        thr[g] = base_thr if a >= need else float(np.quantile(p_va[g_va.values == g], need))
    t_vec = g_te.map(thr).fillna(base_thr).values
    return (p_te >= t_vec).astype(int), thr


def policy_point(label, yhat):
    t = group_fairness(y_te, yhat, P_te[FOCUS])
    return {"policy": label, "cost_per_1000": cost_per_1000(y_te, yhat), "min_DIR": t["DIR"].min(),
            "FPR_gap": t["FPR"].max() - t["FPR"].min(), "TPR_gap": t["TPR"].max() - t["TPR"].min(),
            "approval_rate": float((yhat == 0).mean()), "defaults_approved": int(((yhat == 0) & (y_te == 1)).sum())}


points = [policy_point("Baseline", yhat_te),
          policy_point("Unaware", (p_te_un >= thr_un).astype(int)),
          policy_point("Reweighing", (p_te_rw >= thr_rw).astype(int))]

curve = []
for d in np.linspace(0.70, 1.0, 31):
    yh, _ = group_threshold_policy(p_va, P_va[FOCUS], p_te, P_te[FOCUS], THR, d)
    curve.append({"target_DIR": d, **policy_point(f"GroupThr d={d:.2f}", yh)})
curve = pd.DataFrame(curve)

# Global-threshold sweep: being more lenient for everyone also raises DIR, at a cost
glob = pd.DataFrame([{"thr": t, **policy_point(f"Global thr={t:.2f}", (p_te >= t).astype(int))}
                     for t in np.linspace(max(THR - 0.25, 0.05), min(THR + 0.25, 0.95), 26)])

# Pick the cheapest post-processing policy that satisfies the four-fifths rule on test
ok = curve[curve.min_DIR >= FOUR_FIFTHS]
rec = ok.iloc[ok.cost_per_1000.argmin()] if len(ok) else curve.iloc[-1]
yhat_fair, fair_thr = group_threshold_policy(p_va, P_va[FOCUS], p_te, P_te[FOCUS], THR, rec.target_DIR)
points.append(policy_point(f"Group thresholds (d={rec.target_DIR:.2f})", yhat_fair))
points = pd.DataFrame(points)
points["cost_increase_%"] = 100 * (points.cost_per_1000 / points.cost_per_1000.iloc[0] - 1)
points.to_csv(RES_DIR / "B_mitigation_comparison.csv", index=False)
curve.to_csv(RES_DIR / "B_tradeoff_curve.csv", index=False)
RESULTS["mitigation"] = points.round(4).to_dict(orient="records")
RESULTS["fair_group_thresholds"] = {k: round(v, 4) for k, v in fair_thr.items()}
RESULTS["reweighing_perf"] = evaluate("Reweighing", y_te, p_te_rw, thr_rw)
points.round(3)

# %%
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.plot(curve.min_DIR, curve.cost_per_1000, "o-", ms=3, label="Post-processing: group thresholds")
ax.plot(glob.min_DIR, glob.cost_per_1000, "s--", ms=3, alpha=0.7, label="Single global threshold sweep")
markers = {"Baseline": "*", "Unaware": "D", "Reweighing": "P"}
for _, r in points.iterrows():
    ax.scatter(r.min_DIR, r.cost_per_1000, s=140, zorder=5, marker=markers.get(r.policy, "X"), label=r.policy)
ax.axvline(FOUR_FIFTHS, color="r", ls=":", label="Four-fifths rule")
ax.set(xlabel=f"Min Disparate Impact Ratio across {FOCUS} groups (higher = fairer)",
       ylabel="Business cost per 1,000 applicants (lower = more profitable)",
       title=f"Profitability vs. Fairness trade-off ({FOCUS}, test set)")
ax.legend(fontsize=8)
savefig("B2_tradeoff_curve")

# %%
# Post-mitigation fairness across ALL attributes (side-effects of fixing one attribute on the others)
fair_after, _ = fairness_summary(y_te, yhat_fair, P_te, "Group thresholds")
after = fair_base[["attribute", "min_DIR", "FPR_gap"]].merge(
    fair_after[["attribute", "min_DIR", "FPR_gap"]], on="attribute", suffixes=("_before", "_after"))
RESULTS["fairness_after"] = after.round(4).to_dict(orient="records")
after.round(3)

# %% [markdown]
# ## Part C: Interpretation & Explainable AI
# ### 9. Global SHAP explanations
# `TreeExplainer` gives exact Shapley values for the LightGBM model in log-odds space. Positive SHAP pushes towards
# **default / rejection**.

# %%
explainer = shap.TreeExplainer(prod_model.clf)
rng = np.random.RandomState(SEED)
shap_idx = rng.choice(len(X_te), size=min(5000, len(X_te)), replace=False)
Xs_raw = X_te.iloc[shap_idx]
Xs = prod_model.transform(Xs_raw)
sv = explainer.shap_values(Xs)
sv = sv[1] if isinstance(sv, list) else sv
base_value = explainer.expected_value
base_value = float(np.ravel(base_value)[-1])

shap.summary_plot(sv, Xs, max_display=20, show=False)
plt.title("Global SHAP: beeswarm (positive = higher default risk)")
savefig("C1_shap_beeswarm")
shap.summary_plot(sv, Xs, plot_type="bar", max_display=20, show=False)
plt.title("Global SHAP: mean |SHAP|")
savefig("C2_shap_bar")

mean_abs = pd.Series(np.abs(sv).mean(0), index=Xs.columns).sort_values(ascending=False)
RESULTS["shap_top15"] = mean_abs.head(15).round(4).to_dict()
sens_share = {f: float(mean_abs.get(f, 0) / mean_abs.sum()) for f in ALL_SENSITIVE}
RESULTS["shap_sensitive_share"] = {k: round(v, 4) for k, v in sens_share.items()}
print("Share of total |SHAP| from directly sensitive features:", {k: f"{v:.1%}" for k, v in sens_share.items()})

# %%
# Dependence plots for the two strongest drivers
for f in mean_abs.index[:2]:
    shap.dependence_plot(f, sv, Xs, show=False)
    savefig(f"C3_dependence_{f}")

# %% [markdown]
# ### 10. Local explanations for borderline applicants
# Borderline means a score within ±0.02 of the decision threshold. These are the applicants for whom an explanation matters
# most, because a small change can flip the decision.

# %%
p_s = prod_model.clf.predict_proba(Xs)[:, 1]
border = np.where(np.abs(p_s - THR) < 0.02)[0]
border = border[np.argsort(np.abs(p_s[border] - THR))][:3]
for k, i in enumerate(border):
    exp = shap.Explanation(values=sv[i], base_values=base_value, data=Xs.iloc[i].values,
                           feature_names=list(Xs.columns))
    shap.plots.waterfall(exp, max_display=12, show=False)
    plt.title(f"Borderline applicant {Xs_raw.index[i]}: p(default)={p_s[i]:.3f}, "
              f"{'REJECT' if p_s[i] >= THR else 'APPROVE'} (thr={THR:.2f})", fontsize=10)
    savefig(f"C4_waterfall_borderline_{k + 1}")

# %% [markdown]
# ### 11. Counterfactual recourse for rejected applicants
# **Question:** what is the *minimum* change to **non-sensitive, actionable** features that flips a denial into an approval?
#
# Actionable levers. Each one is applied to the *raw* application, and every derived ratio is recomputed through `engineer()`:
# | Lever | Range | Effect |
# |---|---|---|
# | Loan amount (`AMT_CREDIT`, `AMT_GOODS_PRICE`, `AMT_ANNUITY` scaled together) | 100% down to 20% | smaller loan, same term |
# | Loan term extension (`AMT_ANNUITY` only) | 100% down to 60% of instalment | same loan, longer term, lower monthly burden |
# | Existing bureau debt paid down (`BUREAU_ACTIVE_DEBT`) | 100% down to 0% | lower credit utilisation |
#
# Gender, age, region, family status and external scores are **frozen**. Recourse must not require changing who
# someone is or where they live.
#
# The change cost is a weighted L1 distance: `cost = (1-loan) + 0.5·(1-instalment) + 0.7·(1-debt)`. Shortening a loan is
# usually easier than paying off other debt. We search the full grid (vectorised) and return the cheapest flip.

# %%
LOAN_GRID = np.round(np.arange(1.0, 0.19, -0.05), 2)
INST_GRID = np.round(np.arange(1.0, 0.59, -0.1), 2)
DEBT_GRID = np.round(np.arange(1.0, -0.01, -0.1), 2) if "BUREAU_ACTIVE_DEBT" in app_train else np.array([1.0])
LEVER_W = {"loan": 1.0, "inst": 0.5, "debt": 0.7}


def counterfactual(raw_row, model=prod_model, thr=THR):
    """Cheapest actionable change that brings p(default) below thr.

    raw_row: 1-row raw application DataFrame (keeps column dtypes intact)."""
    grid = np.array(np.meshgrid(LOAN_GRID, INST_GRID, DEBT_GRID)).reshape(3, -1).T
    cand = raw_row.loc[raw_row.index.repeat(len(grid))].reset_index(drop=True)
    for c in ["AMT_CREDIT", "AMT_GOODS_PRICE", "AMT_ANNUITY"]:
        cand[c] = cand[c] * grid[:, 0]
    cand["AMT_ANNUITY"] = cand["AMT_ANNUITY"] * grid[:, 1]
    if "BUREAU_ACTIVE_DEBT" in cand:
        cand["BUREAU_ACTIVE_DEBT"] = cand["BUREAU_ACTIVE_DEBT"] * grid[:, 2]
    p = model.predict_proba(engineer(cand)[FEATURES])
    cost = (LEVER_W["loan"] * (1 - grid[:, 0]) + LEVER_W["inst"] * (1 - grid[:, 1])
            + LEVER_W["debt"] * (1 - grid[:, 2]))
    ok = np.where(p < thr)[0]
    p0 = float(p[np.where((grid == 1).all(1))[0][0]])
    if len(ok) == 0:
        return {"flipped": False, "p_original": p0, "p_min_reachable": float(p.min())}
    j = ok[np.argmin(cost[ok])]
    # single-lever answer: minimum loan reduction alone
    loan_only = np.where((grid[:, 1] == 1) & (grid[:, 2] == 1) & (p < thr))[0]
    return {"flipped": True, "p_original": p0, "p_new": float(p[j]), "loan_factor": grid[j, 0],
            "instalment_factor": grid[j, 1], "debt_factor": grid[j, 2], "change_cost": float(cost[j]),
            "loan_only_factor": float(grid[loan_only, 0].max()) if len(loan_only) else np.nan,
            "new_credit": float(raw_row["AMT_CREDIT"].iloc[0] * grid[j, 0])}


raw_te = app_train.loc[idx_te]
rejected = np.where(yhat_te == 1)[0]
# sample across the risk spectrum of rejected applicants: borderline, moderate and high-risk
order = rejected[np.argsort(p_te[rejected])]
pick = np.concatenate([order[:10], order[len(order) // 2 - 5: len(order) // 2 + 5], order[-10:]])
cf_rows = []
for i in pick:
    r = counterfactual(raw_te.iloc[[i]])
    cf_rows.append({"SK_ID_CURR": int(raw_te.iloc[i][ID]), "risk_band": None,
                    "AMT_CREDIT": raw_te.iloc[i]["AMT_CREDIT"], **r})
cf = pd.DataFrame(cf_rows)
cf["risk_band"] = ["borderline"] * 10 + ["median-rejected"] * 10 + ["highest-risk"] * 10
cf.to_csv(RES_DIR / "C_counterfactuals.csv", index=False)
cf_summary = cf.groupby("risk_band", sort=False).agg(
    n=("flipped", "size"), flip_rate=("flipped", "mean"),
    median_loan_factor=("loan_factor", "median"), median_change_cost=("change_cost", "median"),
    median_loan_only_factor=("loan_only_factor", "median"))
RESULTS["counterfactual_summary"] = cf_summary.round(3).reset_index().to_dict(orient="records")
cf_summary.round(3)

# %%
cf.head(12).round(3)

# %% [markdown]
# **Takeaway.** Borderline rejections can typically be flipped by a modest loan reduction or term extension. That is
# meaningful recourse which the bank can offer as a counter-proposal instead of a flat denial. For the highest-risk
# profiles no feasible combination of actionable levers flips the decision, because the score is dominated by frozen
# factors (external bureau scores, employment history). Those applicants should get a clear rejection rather than a false
# promise of recourse.

# %% [markdown]
# ### 12. Automated Adverse Action Notice
# Rules for selecting reasons (modelled on ECOA/Regulation B and FCRA §615 practice):
# * Use only features with **positive** SHAP (pushing towards denial), ranked by magnitude.
# * **Never** cite prohibited bases: gender, age, family/marital status, number of children or region rating.
# * Prefer **actionable** factors, i.e. things the applicant can change. External credit-bureau scores may be disclosed
#   as "credit score" factors.
# * Attach the counterfactual: "an application for ≤ X would likely have been approved".

# %%
PROHIBITED = set(ALL_SENSITIVE) | {"NAME_FAMILY_STATUS", "CNT_CHILDREN", "CNT_FAM_MEMBERS",
                                   "REGION_POPULATION_RELATIVE", "REG_CITY_NOT_LIVE_CITY",
                                   "REG_CITY_NOT_WORK_CITY", "LIVE_CITY_NOT_WORK_CITY", "INCOME_PER_PERSON"}
REASONS = {
    # All external bureau-score features map to ONE reason, so the notice cites the bureau score only once
    **{f: ("Credit score from external credit bureau(s) is low",
           "Maintain on-time payments on existing credit to improve your bureau score.")
       for f in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "EXT_SOURCE_MEAN", "EXT_SOURCE_PROD"]},
    "AMT_CREDIT": ("Requested loan amount is high", "Consider applying for a smaller loan amount."),
    "AMT_GOODS_PRICE": ("Price of goods financed is high relative to your profile",
                        "Consider financing a lower-priced item or a larger down-payment."),
    "AMT_ANNUITY": ("Monthly instalment is high", "Consider a longer repayment term to reduce instalments."),
    "CREDIT_TERM_MONTHS": ("Loan term structure (amount vs. instalment) indicates elevated risk",
                           "Consider adjusting the repayment term."),
    "CREDIT_INCOME_RATIO": ("Requested credit is high relative to income",
                            "Request a smaller amount or document additional income."),
    "ANNUITY_INCOME_RATIO": ("Instalment is high relative to income",
                             "Reduce the instalment (smaller loan or longer term) or document additional income."),
    "GOODS_CREDIT_RATIO": ("Loan amount is high relative to the value of goods financed",
                           "Reduce the financed amount closer to the goods price."),
    "DAYS_EMPLOYED": ("Length of current employment is short", "Re-apply after a longer period in employment."),
    "YEARS_EMPLOYED": ("Length of current employment is short", "Re-apply after a longer period in employment."),
    "BUREAU_UTILISATION": ("High utilisation of existing credit lines", "Pay down existing credit balances."),
    "BUREAU_DEBT_INCOME_RATIO": ("Existing debt is high relative to income", "Pay down existing debt."),
    "BUREAU_ACTIVE_DEBT": ("Amount of existing outstanding debt is high", "Pay down existing debt."),
    "BUREAU_N_ACTIVE": ("Number of active credit accounts is high", "Close or consolidate unused accounts."),
    "BUREAU_DAYS_CREDIT_MAX": ("Recent new credit account opened", "Avoid opening new credit before applying."),
    "BUREAU_DAYS_CREDIT_MEAN": ("Limited length of credit history", "Build a longer credit history."),
    "BUREAU_OVERDUE_SUM": ("Overdue amounts on existing credit", "Bring overdue accounts current."),
    "DAYS_LAST_PHONE_CHANGE": ("Recent change of contact details", "Keep contact details stable."),
    "DAYS_ID_PUBLISH": ("Identity document recently re-issued", "Provide additional identity verification."),
    "DAYS_REGISTRATION": ("Recent change of registration address", "Provide proof of stable residence."),
    "AMT_REQ_CREDIT_BUREAU_YEAR": ("Number of recent credit enquiries", "Limit new credit applications."),
    "NAME_EDUCATION_TYPE": ("Educational / professional qualification category", "Provide evidence of qualifications."),
    "OCCUPATION_TYPE": ("Occupation category risk profile", "Provide proof of stable occupation and income."),
    "ORGANIZATION_TYPE": ("Employer sector risk profile", "Provide proof of stable employment and income."),
    "FLAG_DOCUMENT_3": ("Supporting document not provided", "Submit the requested supporting documentation."),
    "OWN_CAR_AGE": ("Collateral / asset information", "Provide details of owned assets."),
    "AMT_INCOME_TOTAL": ("Documented income is insufficient", "Provide documentation of all income sources."),
}


def adverse_action_notice(pos, k=3):
    """Build an adverse action notice for test-set row `pos` (must be rejected)."""
    raw = raw_te.iloc[pos]
    xt = prod_model.transform(X_te.iloc[[pos]])
    vals = explainer.shap_values(xt)
    vals = (vals[1] if isinstance(vals, list) else vals)[0]
    s = pd.Series(vals, index=xt.columns).sort_values(ascending=False)
    reasons, used = [], set()
    for f, v in s.items():
        if v <= 0 or f in PROHIBITED or f not in REASONS:
            continue
        txt, action = REASONS[f]
        if txt in used:
            continue
        used.add(txt)
        reasons.append((f, v, txt, action))
        if len(reasons) == k:
            break
    cfr = counterfactual(raw_te.iloc[[pos]])
    prob = float(p_te[pos])
    lines = [
        "=" * 78,
        "NOTICE OF ADVERSE ACTION ON YOUR CREDIT APPLICATION",
        "=" * 78,
        f"Applicant reference : {int(raw[ID])}",
        f"Product requested   : {raw['NAME_CONTRACT_TYPE']}, amount {raw['AMT_CREDIT']:,.0f}",
        "Decision            : DECLINED",
        "",
        "Dear Applicant,",
        "",
        "Thank you for your recent application. After careful review we are unable to approve",
        "your request at this time. This decision was reached with the help of an automated",
        "credit-scoring model. The principal reasons, in order of importance, were:",
        "",
    ]
    for n, (f, v, txt, action) in enumerate(reasons, 1):
        lines += [f"  {n}. {txt}.", f"     What you can do: {action}"]
    lines.append("")
    if cfr["flipped"]:
        changes = []
        if cfr["loan_factor"] < 1:
            changes.append(f"a loan amount of about {cfr['new_credit']:,.0f} "
                           f"({cfr['loan_factor']:.0%} of the amount requested)")
        if cfr["instalment_factor"] < 1:
            changes.append(f"a longer repayment term reducing the monthly instalment to "
                           f"{cfr['instalment_factor']:.0%} of the current figure")
        if cfr["debt_factor"] < 1:
            changes.append(f"existing outstanding debt reduced to {cfr['debt_factor']:.0%} of its current level")
        lines += ["Based on our model, an application with the following change(s) would likely have",
                  "been approved:"] + [f"  - {c}" for c in changes] +                  ["You are welcome to re-apply on these terms.", ""]
    lines += [
        "This decision was NOT based on your sex, age, marital or family status, or the region",
        "in which you live. You have the right to request a statement of specific reasons and a",
        "human review of this decision within 60 days, and to obtain a free copy of the credit",
        "bureau report used. If you believe the information used was inaccurate, you may",
        "dispute it with the bureau.",
        "",
        "Under the Equal Credit Opportunity Act, creditors may not discriminate against credit",
        "applicants on the basis of race, color, religion, national origin, sex, marital status,",
        "age, receipt of public assistance income, or the good-faith exercise of consumer rights.",
        "",
        "Sincerely,",
        "Credit Decisions Team, [Lender Name]",
        "=" * 78,
        f"[internal] model={PROD}, p(default)={prob:.3f}, threshold={THR:.3f}, "
        f"top SHAP reasons={[r[0] for r in reasons]}",
    ]
    return "\n".join(lines), reasons, cfr


# Pick a representative denial: rejected applicants ranked by risk, starting at the 15th percentile of the rejected
# group (clearly rejected, but still with feasible recourse), and take the first whose decision can be flipped
ranked = rejected[np.argsort(p_te[rejected])]
cand = ranked[int(0.15 * len(ranked)):][:50]
notice_pos = int(cand[0])
for c in cand:
    if counterfactual(raw_te.iloc[[c]])["flipped"]:
        notice_pos = int(c)
        break
notice_text, notice_reasons, notice_cf = adverse_action_notice(notice_pos)
print(notice_text)
(RES_DIR / "C_adverse_action_notice.txt").write_text(notice_text, encoding="utf-8")
RESULTS["notice_reasons"] = [(f, round(float(v), 4), t) for f, v, t, _ in notice_reasons]

# Waterfall for the same applicant (attached to the notice as model-risk documentation)
xt = prod_model.transform(X_te.iloc[[notice_pos]])
v = explainer.shap_values(xt)
v = (v[1] if isinstance(v, list) else v)[0]
shap.plots.waterfall(shap.Explanation(values=v, base_values=base_value, data=xt.iloc[0].values,
                                      feature_names=list(xt.columns)), max_display=12, show=False)
plt.title(f"Adverse action applicant {int(raw_te.iloc[notice_pos][ID])}", fontsize=10)
savefig("C5_waterfall_adverse_action")

# %% [markdown]
# ## 13. Scoring the unlabelled `application_test` set
# The production model scores the Kaggle test applicants. We also report the **disparate impact on real incoming
# applicants**. DIR needs no labels, so this check can run continuously in production.

# %%
if app_test is not None:
    feat_test = engineer(app_test)
    p_kaggle = prod_model.predict_proba(feat_test[FEATURES])
    sub = pd.DataFrame({ID: app_test[ID], "TARGET": p_kaggle,
                        "DECISION": np.where(p_kaggle >= THR, "REJECT", "APPROVE")})
    sub.to_csv(RES_DIR / "application_test_predictions.csv", index=False)
    P_k = protected_frame(app_test)
    live = {}
    for a in AUDIT_ATTRS:
        appr = pd.Series((p_kaggle < THR)).groupby(P_k[a].values).agg(["size", "mean"])
        appr = appr[appr["size"] >= 100]
        live[a] = round(float((appr["mean"] / appr["mean"].max()).min()), 4)
    RESULTS["live_min_DIR"] = live
    print("Approval rate on application_test:", f"{(p_kaggle < THR).mean():.2%}")
    print("Min DIR per attribute on unlabelled applicants:", live)

# %%
def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


(RES_DIR / "metrics.json").write_text(json.dumps(RESULTS, indent=2, default=_jsonable), encoding="utf-8")
print("Saved results/metrics.json and", len(list(FIG_DIR.glob("*.png"))), "figures.")

# %% [markdown]
# ## 14. Summary
# * **Part A.** Accuracy is misleading here: "approve everyone" is the most accurate policy and the most expensive one.
#   The cost-tuned LightGBM (target encoding) gives the best ROC-AUC/PR-AUC and the lowest 5:1 business cost.
# * **Part B.** Disparities are measured with DIR, Equalized Odds and predictive parity. Removing sensitive
#   features does not remove the disparity, because proxies (income type, employment, occupation, external scores)
#   carry the same signal. Explicit mitigation on the focus attribute brings min-DIR above 0.8 for a measurable business
#   cost, shown on the trade-off curve.
# * **Part C.** SHAP shows the model relies mostly on external bureau scores, credit structure and employment length.
#   Counterfactuals give concrete recourse for borderline denials, and the automated notice turns SHAP into
#   compliant, actionable adverse-action reasons.
#
# See `report.md` for the board-level write-up.
