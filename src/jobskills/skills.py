"""Skill demand tables: how often a skill is asked for, and with what."""
import itertools
from collections import Counter

import numpy as np
import pandas as pd


def with_skills(postings):
    """Only postings where at least one skill was extracted (about 85% of them)."""
    return postings[postings["n_skills"] > 0]


def demand(postings, by=None, min_postings=200):
    """Share of postings that mention each skill, optionally per group (e.g. role or country)."""
    p = with_skills(postings)
    if by is None:
        e = p.explode("skills")
        return (e["skills"].value_counts() / len(p)).rename("share").to_frame()
    sizes = p.groupby(by).size().rename("n_postings")
    sizes = sizes[sizes >= min_postings]
    e = p[p[by].isin(sizes.index)].explode("skills")
    counts = e.groupby([by, "skills"]).size().rename("n").reset_index()
    counts = counts.merge(sizes.reset_index(), on=by)
    counts["share"] = counts["n"] / counts["n_postings"]
    return counts.sort_values([by, "share"], ascending=[True, False]).reset_index(drop=True)


def top_skills(postings, k=60):
    return list(with_skills(postings).explode("skills")["skills"].value_counts().head(k).index)


def cooccurrence(postings, skills):
    """Lift matrix: P(a and b) / (P(a) P(b)). Above 1 means the pair shows up together more than chance."""
    p = with_skills(postings)
    keep = set(skills)
    pair_counts, single = Counter(), Counter()
    for lst in p["skills"]:
        s = sorted(keep.intersection(lst))
        single.update(s)
        pair_counts.update(itertools.combinations(s, 2))
    n = len(p)
    lift = pd.DataFrame(np.nan, index=skills, columns=skills)
    for (a, b), c in pair_counts.items():
        v = (c / n) / ((single[a] / n) * (single[b] / n))
        lift.loc[a, b] = lift.loc[b, a] = v
    return lift


def monthly_share(postings, skills, country=None):
    p = with_skills(postings)
    if country:
        p = p[p["job_country"] == country]
    sizes = p.groupby("month").size()
    e = p.explode("skills")
    e = e[e["skills"].isin(skills)]
    return (e.groupby(["month", "skills"]).size().unstack(fill_value=0).div(sizes, axis=0))[skills]


def naive_premium(salaries, skills):
    """Median salary of postings that list the skill vs. those that don't. Confounded on purpose:
    this is the number you see in most blog posts, and notebook 05 shows how much of it is just role and seniority."""
    rows = []
    for s in skills:
        has = salaries["skills"].map(lambda lst, s=s: s in lst)
        rows.append({"skill": s, "n": int(has.sum()),
                     "median_with": salaries.loc[has, "salary_year_avg"].median(),
                     "median_without": salaries.loc[~has, "salary_year_avg"].median()})
    out = pd.DataFrame(rows)
    out["naive_premium"] = out["median_with"] / out["median_without"] - 1
    return out.sort_values("naive_premium", ascending=False).reset_index(drop=True)
