"""Salary models: hedonic OLS for interpretable skill premiums, plus Ridge and LightGBM for prediction."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold

CONTROLS = ["job_title_short", "seniority", "region"]
BASE_LEVELS = {"job_title_short": "Data Analyst", "seniority": "mid", "region": "Rest of US"}


def skill_vocab(salaries, min_count=100):
    counts = salaries.explode("skills")["skills"].value_counts()
    return sorted(counts[counts >= min_count].index)


def skill_col(s):
    return "skill_" + s.replace(" ", "_").replace(".", "").replace("/", "_").replace("+", "p").replace("#", "sharp")


def design_matrix(salaries, vocab, include_skills=True):
    """One row per posting. Dummies for role, seniority and region (with fixed base levels), flags, skill dummies."""
    X = pd.DataFrame(index=salaries.index)
    for col in CONTROLS:
        levels = sorted(salaries[col].dropna().unique())
        for lv in levels:
            if lv != BASE_LEVELS[col]:
                X[f"{col}={lv}"] = (salaries[col] == lv).astype(float)
    # no separate remote flag: in this data work_from_home == (location is "Anywhere") == region "Remote/anywhere"
    X["no_degree_mention"] = salaries["job_no_degree_mention"].astype(float)
    X["health_insurance"] = salaries["job_health_insurance"].astype(float)
    X["no_skills_listed"] = (salaries["n_skills"] == 0).astype(float)
    if include_skills:
        index = {s: i for i, s in enumerate(vocab)}
        dummies = np.zeros((len(salaries), len(vocab)))
        for row, lst in enumerate(salaries["skills"]):
            for s in lst:
                if s in index:
                    dummies[row, index[s]] = 1.0
        X = pd.concat([X, pd.DataFrame(dummies, index=X.index, columns=[skill_col(s) for s in vocab])], axis=1)
    return X


def fit_ols(salaries, vocab):
    """log(salary) ~ controls + skills, standard errors clustered by company
    (one company posts many near-identical jobs, so rows are not independent)."""
    X = sm.add_constant(design_matrix(salaries, vocab))
    y = salaries["log_salary"]
    groups = salaries["company_name"].fillna("unknown").astype("category").cat.codes
    return sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": groups})


def premiums(ols, vocab):
    """Skill coefficients as % premiums, with 95% CIs. exp(b)-1 because the target is log salary."""
    rows = []
    ci = ols.conf_int()
    for s in vocab:
        c = skill_col(s)
        rows.append({"skill": s, "coef": ols.params[c], "p": ols.pvalues[c],
                     "premium": np.expm1(ols.params[c]),
                     "lo": np.expm1(ci.loc[c, 0]), "hi": np.expm1(ci.loc[c, 1])})
    return pd.DataFrame(rows).sort_values("premium", ascending=False).reset_index(drop=True)


def _lgbm(**kw):
    import lightgbm as lgb
    params = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=30,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  n_jobs=1, verbose=-1, random_state=0)
    params.update(kw)
    return lgb.LGBMRegressor(**params)


def company_folds(salaries, n_splits=5):
    """GroupKFold on company: a company's postings never sit in both train and test.
    Without this the model memorises company pay bands and the CV score is too optimistic."""
    groups = salaries["company_name"].fillna("unknown")
    return list(GroupKFold(n_splits=n_splits).split(salaries, groups=groups))


def cross_validate(salaries, vocab, n_splits=5):
    """Out-of-fold predictions for each model. Returns (metrics table, oof predictions)."""
    y = salaries["log_salary"].to_numpy()
    X_ctrl = design_matrix(salaries, vocab, include_skills=False).to_numpy()
    X_full = design_matrix(salaries, vocab).to_numpy()
    oof = {m: np.zeros(len(y)) for m in ["role median", "Ridge (controls only)", "Ridge (controls + skills)",
                                          "LightGBM (controls + skills)"]}
    for tr, te in company_folds(salaries, n_splits):
        train = salaries.iloc[tr]
        med = train.groupby(["job_title_short", "seniority"])["log_salary"].median()
        role_med = train.groupby("job_title_short")["log_salary"].median()
        test = salaries.iloc[te]
        key = list(zip(test["job_title_short"], test["seniority"]))
        oof["role median"][te] = [med.get(k, role_med.get(k[0], np.median(y[tr]))) for k in key]
        oof["Ridge (controls only)"][te] = Ridge(alpha=1.0).fit(X_ctrl[tr], y[tr]).predict(X_ctrl[te])
        oof["Ridge (controls + skills)"][te] = Ridge(alpha=1.0).fit(X_full[tr], y[tr]).predict(X_full[te])
        oof["LightGBM (controls + skills)"][te] = _lgbm().fit(X_full[tr], y[tr]).predict(X_full[te])
    actual = np.exp(y)
    rows = []
    for m, pred in oof.items():
        rows.append({"model": m, "MAE ($)": mean_absolute_error(actual, np.exp(pred)),
                     "MdAPE": np.median(np.abs(np.exp(pred) / actual - 1)),
                     "R2 (log)": r2_score(y, pred)})
    return pd.DataFrame(rows), pd.DataFrame(oof, index=salaries.index)


def fit_lgbm(salaries, vocab):
    X = design_matrix(salaries, vocab)
    return _lgbm().fit(X, salaries["log_salary"]), X


def shap_skill_effects(model, X, vocab):
    """Average SHAP value of each skill dummy among postings that list it, as a % effect.
    Comparable in spirit to the OLS premium, but lets the effect depend on the rest of the posting."""
    import shap
    sv = shap.TreeExplainer(model).shap_values(X)
    sv = pd.DataFrame(sv, columns=X.columns, index=X.index)
    rows = []
    for s in vocab:
        c = skill_col(s)
        on = X[c] == 1
        rows.append({"skill": s, "shap_premium": np.expm1(sv.loc[on, c].mean() - sv.loc[~on, c].mean()),
                     "mean_abs_shap": sv[c].abs().mean()})
    return pd.DataFrame(rows), sv
