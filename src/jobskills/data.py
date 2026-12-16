"""Loading and cleaning the data_jobs postings."""
import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_FILE = ROOT / "data" / "raw" / "data_jobs.csv"
POSTINGS_FILE = ROOT / "data" / "processed" / "postings.parquet"
SALARY_FILE = ROOT / "data" / "processed" / "us_salaries.parquet"

US_STATES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
    "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia", "FL": "Florida", "GA": "Georgia",
    "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas",
    "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts",
    "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
    "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico",
    "NY": "New York", "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma",
    "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota",
    "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
    "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
}
_STATE_NAMES = {v: k for k, v in US_STATES.items()}
_STATE_ABBR = re.compile(r",\s*([A-Z]{2})$")
_OTHERS = re.compile(r"\s*\(\+\d+ others?\)$")  # "Austin, TX (+3 others)": same job posted in several places

# Broad cost-of-labour regions; 50 state dummies on ~17k rows would be too thin for many states.
REGION = {
    "West Coast": ["CA", "WA", "OR"],
    "Northeast": ["NY", "NJ", "MA", "CT", "PA", "RI", "NH", "VT", "ME", "DC", "MD", "DE", "VA"],
}


def parse_list(x):
    if isinstance(x, str) and x.startswith("["):
        return ast.literal_eval(x)
    return []


def us_state(location):
    """Two-letter state code from 'Austin, TX' or 'Texas', else None."""
    if not isinstance(location, str):
        return None
    location = _OTHERS.sub("", location.strip())
    m = _STATE_ABBR.search(location)
    if m and m.group(1) in US_STATES:
        return m.group(1)
    return _STATE_NAMES.get(location)


def looks_us(location):
    if not isinstance(location, str):
        return False
    return _OTHERS.sub("", location.strip()) in ("United States", "Anywhere") or us_state(location) is not None


def seniority(title):
    t = str(title).lower()
    if re.search(r"\b(intern|internship|trainee|graduate|entry[- ]level)\b", t):
        return "entry"
    if re.search(r"\b(junior|jr\.?|associate)\b", t):
        return "junior"
    if re.search(r"\b(director|head of|vp|vice president|chief)\b", t):
        return "director"
    if re.search(r"\b(principal|staff|lead|manager)\b", t):
        return "lead"
    if re.search(r"\b(senior|sr\.?|iii|iv)\b", t):
        return "senior"
    return "mid"


def region(state, location):
    if location == "Anywhere":
        return "Remote/anywhere"
    if state is None:
        return "Unknown"
    for name, states in REGION.items():
        if state in states:
            return name
    return "Rest of US"


def load_raw(path=RAW_FILE):
    return pd.read_csv(path)


def clean(raw):
    d = raw.copy()
    d["job_posted_date"] = pd.to_datetime(d["job_posted_date"])
    d["month"] = d["job_posted_date"].dt.to_period("M").astype(str)

    # 1. The "Sudan" rows: search_location is Sudan, but the jobs are in Phoenix, Houston, "Anywhere" ...
    #    The country was taken from the search setting, not the job. Recover the US ones, drop the rest.
    sudan = d["job_country"] == "Sudan"
    recover = sudan & d["job_location"].map(looks_us)
    d["country_fixed"] = recover
    d.loc[recover, "job_country"] = "United States"
    d = d[~(sudan & ~recover)]

    # 2. The same posting often appears on several job boards.
    d = d.drop_duplicates(["job_title", "company_name", "job_location", "job_posted_date"])

    d["skills"] = d["job_skills"].map(parse_list)
    d["n_skills"] = d["skills"].str.len()
    d["seniority"] = d["job_title"].map(seniority)
    d["state"] = d["job_location"].map(us_state)
    d.loc[d["job_country"] != "United States", "state"] = None
    d["region"] = [region(s, loc) if c == "United States" else None
                   for s, loc, c in zip(d["state"], d["job_location"], d["job_country"])]
    keep = ["job_title_short", "job_title", "job_location", "job_via", "job_schedule_type", "job_work_from_home",
            "job_no_degree_mention", "job_health_insurance", "job_country", "country_fixed", "state", "region",
            "job_posted_date", "month", "salary_rate", "salary_year_avg", "salary_hour_avg", "company_name",
            "skills", "n_skills", "seniority", "job_type_skills"]
    return d[keep].reset_index(drop=True)


def salary_table(postings):
    """US postings with an annual salary: the modelling set.

    India has 582 'salaries' in the raw file, but all of them come from one remote-jobs board
    and are USD figures for global roles, so they say nothing about Indian pay. Only the US
    has enough real salary data.
    """
    s = postings[(postings["job_country"] == "United States") & postings["salary_year_avg"].notna()].copy()
    # a handful of $900k+ 'salaries' are typos or equity-inclusive executive roles
    if len(s) >= 1000:
        lo, hi = s["salary_year_avg"].quantile([0.001, 0.999])
        s = s[s["salary_year_avg"].between(lo, hi)]
    s["log_salary"] = np.log(s["salary_year_avg"])
    return s.reset_index(drop=True)


def load_postings():
    return pd.read_parquet(POSTINGS_FILE)


def load_salaries():
    return pd.read_parquet(SALARY_FILE)
