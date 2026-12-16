import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jobskills.data import clean, looks_us, parse_list, salary_table, seniority, us_state  # noqa: E402
from jobskills.models import company_folds, design_matrix  # noqa: E402
from jobskills.recommend import recommend  # noqa: E402


def _raw(rows):
    base = {"job_title_short": "Data Analyst", "job_title": "Data Analyst", "job_location": "Austin, TX",
            "job_via": "via LinkedIn", "job_schedule_type": "Full-time", "job_work_from_home": False,
            "search_location": "Texas, United States", "job_posted_date": "2023-03-01 10:00:00",
            "job_no_degree_mention": False, "job_health_insurance": False, "job_country": "United States",
            "salary_rate": None, "salary_year_avg": np.nan, "salary_hour_avg": np.nan, "company_name": "Acme",
            "job_skills": "['sql', 'excel']", "job_type_skills": None}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_us_state_parsing():
    assert us_state("Austin, TX") == "TX"
    assert us_state("Richardson, TX   (+3 others)") == "TX"
    assert us_state("Texas") == "TX"
    assert us_state("Bengaluru, Karnataka, India") is None
    assert us_state("London, UK") is None  # two capitals, but not a US state
    assert looks_us("Anywhere") and looks_us("United States (+1 other)")
    assert not looks_us(None)


def test_parse_list_handles_missing():
    assert parse_list("['python', 'sql']") == ["python", "sql"]
    assert parse_list(np.nan) == []


def test_seniority_from_title():
    assert seniority("Senior Data Scientist") == "senior"
    assert seniority("Data Analyst Intern") == "entry"
    assert seniority("Lead Data Engineer") == "lead"
    assert seniority("Director of Analytics") == "director"
    assert seniority("Data Analyst") == "mid"


def test_sudan_rows_moved_to_us_or_dropped():
    raw = _raw([
        {"job_country": "Sudan", "search_location": "Sudan", "job_location": "Dallas, TX", "job_title": "a"},
        {"job_country": "Sudan", "search_location": "Sudan", "job_location": "Anywhere", "job_title": "b"},
        {"job_country": "Sudan", "search_location": "Sudan", "job_location": None, "job_title": "c"},
        {"job_country": "India", "job_location": "Pune, Maharashtra, India", "job_title": "d"},
    ])
    out = clean(raw)
    assert "Sudan" not in set(out["job_country"])
    assert out["country_fixed"].sum() == 2
    assert set(out.loc[out["country_fixed"], "job_country"]) == {"United States"}
    assert len(out) == 3
    assert out.loc[out["job_title"] == "a", "region"].item() == "Rest of US"
    assert out.loc[out["job_title"] == "b", "region"].item() == "Remote/anywhere"


def test_duplicates_dropped_and_salary_us_only():
    raw = _raw([
        {"salary_year_avg": 100000.0, "salary_rate": "year"},
        {"salary_year_avg": 100000.0, "salary_rate": "year"},  # exact duplicate
        {"job_title": "Other", "salary_year_avg": 120000.0, "salary_rate": "year"},
        {"job_country": "India", "job_location": "Anywhere", "job_title": "x", "salary_year_avg": 111000.0},
    ])
    postings = clean(raw)
    assert len(postings) == 3
    sal = salary_table(postings)
    assert set(sal["job_country"]) == {"United States"}
    assert np.allclose(sal["log_salary"], np.log(sal["salary_year_avg"]))


def test_company_folds_never_share_a_company():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"company_name": rng.choice([f"c{i}" for i in range(40)], 400)})
    for tr, te in company_folds(df, n_splits=5):
        assert not set(df["company_name"].iloc[tr]) & set(df["company_name"].iloc[te])


def test_design_matrix_skill_dummies():
    df = pd.DataFrame({
        "job_title_short": ["Data Analyst", "Data Scientist"], "seniority": ["mid", "senior"],
        "region": ["Rest of US", "West Coast"], "job_no_degree_mention": [False, True],
        "job_health_insurance": [True, False], "n_skills": [2, 0], "skills": [["python", "sql"], []]})
    X = design_matrix(df, ["python", "sql", "excel"])
    assert X.loc[0, ["skill_python", "skill_sql", "skill_excel"]].tolist() == [1, 1, 0]
    assert X.loc[1, "no_skills_listed"] == 1
    assert "job_title_short=Data Analyst" not in X.columns  # base level dropped


def test_recommend_coverage_gain():
    postings = pd.DataFrame({
        "job_title_short": ["Data Analyst"] * 3, "job_country": ["India"] * 3,
        "skills": [["sql", "excel"], ["sql", "python"], ["sql", "python", "tableau", "excel"]]})
    postings["n_skills"] = postings["skills"].str.len()
    prem = pd.DataFrame({"skill": ["python"], "premium": [0.06], "lo": [0.04], "hi": [0.08]})
    rec, cov = recommend(postings, prem, "Data Analyst", "India", ["sql"])
    assert np.isclose(cov, (1 / 2 + 1 / 2 + 1 / 4) / 3)
    top = rec.iloc[0]
    assert top["skill"] == "python"
    assert np.isclose(top["coverage_gain"], (1 / 2 + 1 / 4) / 3)
    assert np.isclose(top["score"], top["coverage_gain"] * 1.06)
