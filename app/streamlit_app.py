"""Data skills explorer: what's in demand, what pays, what to learn next.

    streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jobskills.recommend import coverage, recommend, role_postings  # noqa: E402

BLUE, ORANGE, RED, GREY = "#257de0", "#f47230", "#ec4647", "#9a9a9a"
COUNTRIES = ["India", "United States", "United Kingdom", "France", "Germany", "Spain", "Singapore",
             "Netherlands", "Italy", "Canada"]

st.set_page_config(page_title="Data skills: demand, pay, what to learn", layout="wide")


@st.cache_data
def load():
    cols = ["job_title_short", "job_country", "skills", "n_skills"]
    p = pd.read_parquet(ROOT / "data" / "processed" / "postings.parquet", columns=cols)
    p = p[p["job_country"].isin(COUNTRIES) & (p["n_skills"] > 0)].copy()
    p["skills"] = p["skills"].map(list)
    prem = pd.read_csv(ROOT / "reports" / "skill_premiums.csv")
    return p, prem


postings, prem = load()
roles = sorted(postings["job_title_short"].unique())

st.title("Which data skills are in demand, which pay, and what to learn next")
st.caption("785k data job postings from 2023 (Google Jobs, via lukebarousse/data_jobs). "
           "Pay premiums are estimated on 17k US postings with a salary; see the notebooks for the method.")

tab_learn, tab_demand, tab_pay = st.tabs(["What should I learn next?", "Skill demand", "Pay premiums"])

with tab_learn:
    c1, c2 = st.columns(2)
    country = c1.selectbox("Country you're applying in", COUNTRIES, index=0)
    role = c2.selectbox("Target role", roles, index=roles.index("Data Analyst"))
    sub = role_postings(postings, role, country)
    all_skills = sub.explode("skills")["skills"].value_counts()
    known = st.multiselect("Skills you already have", list(all_skills.index[:150]), default=["sql", "excel"])
    if len(sub) < 100:
        st.warning(f"Only {len(sub)} postings for {role} in {country}; the ranking will be noisy.")
    rec, cov = recommend(postings, prem, role, country, known, k=12)
    if rec.empty:
        st.info("No postings for this combination.")
    else:
        top3 = list(rec["skill"].head(3))
        cov3 = coverage(sub, known + top3)
        m1, m2, m3 = st.columns(3)
        m1.metric("Postings analysed", f"{len(sub):,}")
        m2.metric("You cover today", f"{cov:.0%}", help="Average share of a posting's listed skills that you have")
        m3.metric("After the top 3 below", f"{cov3:.0%}", f"+{(cov3 - cov) * 100:.0f} pts")

        fig = go.Figure(go.Bar(
            x=rec["coverage_gain"][::-1] * 100, y=rec["skill"][::-1], orientation="h", marker_color=BLUE,
            customdata=rec[["share_of_postings", "pay_premium"]][::-1].fillna(0).to_numpy(),
            hovertemplate="%{y}: +%{x:.1f} pts coverage<br>in %{customdata[0]:.0%} of postings"
                          "<br>US pay premium %{customdata[1]:+.1%}<extra></extra>"))
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10),
                          title="Coverage gain if you learn this next (pts)", plot_bgcolor="white")
        fig.update_xaxes(gridcolor="#e6e6e6")
        st.plotly_chart(fig, width="stretch")

        show = rec.rename(columns={"skill": "Skill", "share_of_postings": "In % of postings",
                                   "coverage_gain": "Coverage gain", "pay_premium": "US pay premium",
                                   "score": "Score"})
        show = show[["Skill", "In % of postings", "Coverage gain", "US pay premium", "Score"]]
        st.dataframe(show.style.format({"In % of postings": "{:.0%}", "Coverage gain": "{:.3f}",
                                        "US pay premium": "{:+.1%}", "Score": "{:.3f}"}, na_rep="n/a"),
                     hide_index=True, width="stretch")
        st.caption("Score = coverage gain × (1 + US pay premium), where the premium counts only if its 95% CI "
                   "excludes zero. Pay comes from US data, so outside the US it acts as a tie-breaker.")

with tab_demand:
    c1, c2, c3 = st.columns(3)
    a = c1.selectbox("Country A", COUNTRIES, index=0, key="ca")
    b = c2.selectbox("Country B", COUNTRIES, index=1, key="cb")
    r = c3.selectbox("Role", ["All data roles"] + roles, key="dr")

    def shares(country):
        d = postings[postings["job_country"] == country]
        if r != "All data roles":
            d = d[d["job_title_short"] == r]
        return d.explode("skills")["skills"].value_counts() / max(len(d), 1), len(d)

    sa, na = shares(a)
    sb, nb = shares(b)
    top = pd.concat([sa, sb], axis=1, keys=[a, b]).fillna(0)
    top = top.loc[top.max(axis=1).nlargest(20).index][::-1]
    fig = go.Figure()
    fig.add_bar(y=top.index, x=top[a] * 100, name=f"{a} ({na:,})", orientation="h", marker_color=ORANGE)
    fig.add_bar(y=top.index, x=top[b] * 100, name=f"{b} ({nb:,})", orientation="h", marker_color=BLUE)
    fig.update_layout(barmode="group", height=650, margin=dict(l=10, r=10, t=80, b=10), plot_bgcolor="white",
                      title="% of postings that mention the skill",
                      legend=dict(orientation="h", y=1.01, yanchor="bottom", x=0))
    fig.update_xaxes(gridcolor="#e6e6e6")
    st.plotly_chart(fig, width="stretch")

with tab_pay:
    min_n = st.slider("Only skills with at least this many salaried postings", 100, 2000, 300, step=100)
    p = prem[prem["n"] >= min_n].sort_values("premium")
    sig = (p["lo"] > 0) | (p["hi"] < 0)
    colors = [GREY if not s else (BLUE if v > 0 else RED) for s, v in zip(sig, p["premium"])]
    fig = go.Figure()
    fig.add_scatter(x=p["naive_premium"] * 100, y=p["skill"], mode="markers", name="naive (with vs without)",
                    marker=dict(color=ORANGE, size=8, symbol="circle-open"))
    fig.add_scatter(x=p["premium"] * 100, y=p["skill"], mode="markers", name="adjusted for role, seniority, region",
                    marker=dict(color=colors, size=9),
                    error_x=dict(type="data", symmetric=False, array=(p["hi"] - p["premium"]) * 100,
                                 arrayminus=(p["premium"] - p["lo"]) * 100, color="#c8c8c8"))
    fig.add_vline(x=0, line_color="#555")
    fig.update_layout(height=max(400, 18 * len(p)), margin=dict(l=10, r=10, t=80, b=10), plot_bgcolor="white",
                      title="US pay premium, % (adjusted with 95% CI; blue/red = significant, grey = not)",
                      legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0))
    fig.update_xaxes(gridcolor="#e6e6e6")
    st.plotly_chart(fig, width="stretch")
    st.caption("Naive = median salary of postings listing the skill vs. not listing it. Most of that gap is which "
               "job titles list the skill, which is why the adjusted premiums are much smaller.")
