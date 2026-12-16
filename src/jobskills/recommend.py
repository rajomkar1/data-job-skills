"""'What should I learn next?' for a given role and country.

Coverage: for one posting with skill list L, the share of L you already have is |known & L| / |L|.
Averaged over all postings for the role, that's how well your skill set matches the market.
Learning skill X raises it by 1/|L| on every posting that lists X (and that you didn't already cover),
so the gain from X is just mean([X in L] / |L|). It rewards skills that are asked for often AND in
short lists (where each skill matters more), which plain frequency doesn't.

Pay premium comes from the US hedonic regression (notebook 05): India has no usable salary data.
"""
import pandas as pd


def role_postings(postings, role, country):
    p = postings[(postings["job_title_short"] == role) & (postings["job_country"] == country)]
    return p[p["n_skills"] > 0]


def coverage(postings_subset, known):
    known = set(known)
    return postings_subset["skills"].map(lambda lst: len(known.intersection(lst)) / len(lst)).mean()


def recommend(postings, premiums, role, country, known, k=10):
    p = role_postings(postings, role, country)
    if p.empty:
        return pd.DataFrame(), float("nan")
    known = set(known)
    e = p[["skills", "n_skills"]].explode("skills")
    e = e[~e["skills"].isin(known)]
    e["w"] = 1.0 / e["n_skills"]
    gain = (e.groupby("skills")["w"].sum() / len(p)).rename("coverage_gain")
    share = (e.groupby("skills").size() / len(p)).rename("share_of_postings")
    out = pd.concat([gain, share], axis=1).reset_index().rename(columns={"skills": "skill"})
    prem = premiums.set_index("skill")
    out["pay_premium"] = out["skill"].map(prem["premium"])
    # treat premiums whose CI crosses zero as zero, so noise doesn't move the ranking
    sig = out["skill"].map((prem["lo"] > 0) | (prem["hi"] < 0)).fillna(False).astype(bool)
    out["pay_premium_used"] = out["pay_premium"].where(sig, 0.0).fillna(0.0)
    out["score"] = out["coverage_gain"] * (1 + out["pay_premium_used"])
    out = out.sort_values("score", ascending=False).head(k).reset_index(drop=True)
    return out, coverage(p, known)
