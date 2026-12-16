# Which data skills are in demand, and which actually pay?

[![tests](https://github.com/rajomkar1/data-job-skills/actions/workflows/tests.yml/badge.svg)](https://github.com/rajomkar1/data-job-skills/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

I analysed **785,000 data job postings from 2023** to answer three questions every data student asks:

1. Which skills do employers actually ask for, and is that different in India and the US?
2. Which skills come with **higher pay once you compare like with like** (same role, seniority and location)?
3. Given what I already know, **what should I learn next?**

Most "highest-paying skills" charts compare the median salary of postings that mention a skill with those that don't.
I wanted to see how much of that gap is the skill itself, and how much is just the type of job that lists it.

![naive vs adjusted](reports/figures/08_naive_vs_adjusted.png)

## Key findings

- **SQL and Python are the entry ticket everywhere.** Each appears in 60-65% of postings in both the US and India.
- **India leans to data engineering and cloud; the US to analytics.** Azure (+11 pts), Spark (+11), AWS (+8) and
  PySpark (+7) are more common in India. SAS (−12), R (−11), Excel (−10.5) and Tableau (−9) are more common in the US.
- **Naive skill premiums are mostly the job title.** Kafka "pays +28%", Scala +29%, TensorFlow +27%, Excel −26%. Once
  role, seniority and region are held fixed (hedonic regression, errors clustered by company), the typical premium falls
  from 13% to 2%:

  | Skill | Naive premium | Adjusted premium (95% CI) |
  |---|---:|---:|
  | Python | +24% | **+6.1%** (4.5 to 7.8) |
  | PyTorch | +27% | **+5.1%** (1.5 to 8.9) |
  | Kafka | +28% | **+4.8%** (1.7 to 8.0) |
  | Spark | +24% | **+3.1%** (1.0 to 5.4) |
  | SQL | +7% | **+2.3%** (0.6 to 4.2) |
  | TensorFlow | +27% | −0.7% (not significant) |
  | Power BI | −16% | **−2.9%** (−4.6 to −1.2) |
  | Excel | −26% | **−8.1%** (−9.9 to −6.3) |

- **Excel's penalty is real *within* roles** (−6% to −10% inside Data Analyst, Data Scientist and Data Engineer
  postings). Python's premium is biggest for analysts (+11%) and close to zero for data engineers, where everyone
  already lists it.
- **Two very different models agree.** LightGBM + SHAP skill effects correlate 0.90 with the OLS premiums.
- **Skills explain little of salary beyond the job itself.** Role and seniority alone give R² 0.375 on log salary. Adding
  96 skills and a gradient-boosted model reaches 0.451, and the error is still about $26k.
- **The 'what to learn next' path for a Data Analyst in India**, starting from Excel: SQL → Python → Tableau → Power BI
  takes skill coverage from 15% to 54% of the average posting. For a Data Engineer, India ranks **Azure** first while
  the US ranks AWS first.

## Two data problems I had to fix first

- **The "Sudan" bug.** 21,781 postings were labelled Sudan, 8th-largest country in the data. Every one had
  `search_location = Sudan`, but 99.8% were in Dallas, Albuquerque, Phoenix or "Anywhere" (a few said *Amerika Serikat*,
  Indonesian for "United States"). The country came from the scraper's search setting, not from the job. I moved
  21.7k of these postings back to the US, which also added 1,623 salaries.
- **India's "salaries" aren't Indian salaries.** 569 of the 582 came from one remote-jobs board, with a median of $111k.
  That's a US pay level for global remote roles, so India is used for demand only, never for pay.

## How the project went (phases)

| Phase | What I did | Where |
|---|---|---|
| 1. Framing | Demand vs pay vs "what next", and why naive premiums mislead | this README |
| 2. Data & cleaning | Download, the Sudan fix, India salary exclusion, duplicates, seniority from titles, regions | `src/jobskills/data.py`, `01` |
| 3. Demand EDA | Top skills US vs India, role × skill heatmap, co-occurrence lift, 2023 trends, remote/degree flags | `02` |
| 4. Salary EDA | Pay by role, seniority and region; naive skill premiums; why they're confounded | `03` |
| 5. Hedonic regression | OLS on log salary with 96 skill dummies, company-clustered errors, within-role checks | `04` |
| 6. Prediction & SHAP | Ridge and LightGBM with company-grouped CV, leakage check, SHAP vs OLS | `05` |
| 7. Recommender | Coverage-gain score, greedy learning paths, India vs US | `06`, `src/jobskills/recommend.py` |
| 8. App | Streamlit: what to learn next, demand by country/role, pay premiums | `app/` |

![premiums](reports/figures/07_adjusted_premiums.png)

## Model results

Company-grouped 5-fold CV (a company never appears in both train and test), US postings with an annual salary:

| Model | MAE | Median abs % error | R² (log salary) |
|---|---:|---:|---:|
| Median by role and seniority | $27.5k | 17.8% | 0.375 |
| Ridge, controls only | $26.6k | 17.2% | 0.416 |
| Ridge, controls + 96 skills | $26.1k | 16.6% | 0.436 |
| **LightGBM, controls + 96 skills** | **$25.8k** | **16.2%** | **0.451** |

With an ordinary shuffled KFold the same LightGBM model scores R² 0.496. That gap is leakage: big companies post many
near-identical jobs at near-identical pay, so a random split lets the model memorise company pay bands.

## How "what to learn next" works

For a posting that lists skills *L*, you cover |known ∩ L| / |L| of it. The average over all postings for a role and
country is your coverage. Learning skill *x* adds 1/|L| on every posting that lists it, so the gain is
`mean([x in L] / |L|)`. This rewards skills that are common **and** appear in short lists. The gain is multiplied by
(1 + US pay premium) only when the premium is statistically significant, so pay breaks ties and doesn't dominate.

![paths](reports/figures/11_learning_paths.png)

## Things I learned

- **Always check the "obvious" chart against a model.** The naive premium chart is the most shared kind of chart about
  data careers, and its correlation with the adjusted premiums is only 0.50.
- **Cross-validation has to respect how the data was generated.** Grouping by company cost 0.045 R², and that's the
  honest number.
- **Look at your weird categories.** "Sudan" looked like a fun outlier and turned out to be 10% of the US salary data.
- **Some coefficients have no causal story.** Git, Docker and Databricks come out slightly negative. I read that as
  "listed in long nice-to-have lists by lower-paying employers", not "learning Git lowers your pay".

## Limitations

- **Advertised salary is not real pay.** Most figures are the midpoint of a posted range, and only 7.6% of US postings
  include pay, more often in states with pay-transparency laws.
- **Skills come from keyword extraction**, so the data can't tell a hard requirement from a throwaway mention.
- **Associations, not causes.** A PyTorch posting is probably a more research-heavy job in ways the title doesn't show.
- **2023 data only.** Shares moved only a few points over the year, but newer tools are under-counted.
- **Pay comes from the US.** For India the recommender uses pay only as a tie-breaker.

## Run it yourself

```bash
git clone https://github.com/rajomkar1/data-job-skills.git
cd data-job-skills
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .

python -m pytest                   # cleaning, CV split and recommender tests
python scripts/run_analysis.py     # OLS, CV, SHAP -> reports/ (~2 min)
streamlit run app/streamlit_app.py
```

The cleaned data is already in `data/processed/`, so the steps above don't need the 230 MB raw file. To rebuild from
scratch, `python scripts/build_dataset.py` downloads it from Hugging Face first. With `make`: `make install`,
`make test`, `make data`, `make analysis`, `make app`.

**Deploying the app:** on [share.streamlit.io](https://share.streamlit.io) choose this repo and `app/streamlit_app.py`.
It uses the light `app/requirements.txt`.

```
├── .github/workflows/  CI: lint + tests on every push
├── app/                Streamlit app
├── data/               cleaned postings and US salary set (see data/README.md)
├── notebooks/          01-06, the analysis in order
├── reports/            premiums, CV metrics, demand tables, OLS summary, figures
├── scripts/            build dataset, run analysis
├── src/jobskills/      cleaning, demand tables, salary models, recommender, plot style
├── tests/
├── Makefile
└── pyproject.toml
```

## Data

[`lukebarousse/data_jobs`](https://huggingface.co/datasets/lukebarousse/data_jobs) by Luke Barousse (Apache-2.0):
Google Jobs postings for data roles collected during 2023. Details and column descriptions are in
[data/README.md](data/README.md).
