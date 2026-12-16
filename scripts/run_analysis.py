"""Fit the salary models and write the tables the notebooks and the app read.

    python scripts/run_analysis.py

Writes reports/skill_premiums.csv, reports/cv_metrics.csv, reports/demand_by_role.csv,
reports/ols_summary.txt. Takes under a minute on a laptop.
"""
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jobskills.data import load_postings, load_salaries  # noqa: E402
from jobskills.models import cross_validate, fit_lgbm, fit_ols, premiums, shap_skill_effects, skill_vocab  # noqa: E402
from jobskills.skills import demand, naive_premium  # noqa: E402

REPORTS = ROOT / "reports"

if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)
    postings, sal = load_postings(), load_salaries()
    vocab = skill_vocab(sal)
    print(f"{len(sal):,} US salaried postings, {len(vocab)} skills with >= 100 postings")

    ols = fit_ols(sal, vocab)
    (REPORTS / "ols_summary.txt").write_text(ols.summary().as_text())
    table = premiums(ols, vocab)
    table = table.merge(naive_premium(sal, vocab)[["skill", "n", "naive_premium"]], on="skill")
    model, X = fit_lgbm(sal, vocab)
    shap_tbl, _ = shap_skill_effects(model, X, vocab)
    table = table.merge(shap_tbl, on="skill")
    table.to_csv(REPORTS / "skill_premiums.csv", index=False, float_format="%.5f")
    print(f"OLS R2 = {ols.rsquared:.3f}")

    metrics, _ = cross_validate(sal, vocab)
    metrics.to_csv(REPORTS / "cv_metrics.csv", index=False, float_format="%.4f")
    print(metrics.round(3).to_string(index=False))

    d = demand(postings[postings["job_country"].isin(["United States", "India"])].assign(
        group=lambda x: x["job_country"] + " | " + x["job_title_short"]), by="group")
    d[["country", "role"]] = d["group"].str.split(" | ", regex=False, expand=True)
    d.drop(columns="group").to_csv(REPORTS / "demand_by_role.csv", index=False, float_format="%.5f")
