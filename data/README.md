# Data

## Source

[`lukebarousse/data_jobs`](https://huggingface.co/datasets/lukebarousse/data_jobs) on Hugging Face, by Luke Barousse,
licensed **Apache-2.0**. These are 785,741 data-related job postings collected from Google Jobs during 2023, with
skills already extracted from each description.

The raw csv (230 MB) is over GitHub's 100 MB file limit, so it is not committed. `python scripts/build_dataset.py`
downloads it into `data/raw/` and rebuilds the files below.

## Files

| File | Rows | What it is |
|---|---:|---|
| `processed/postings.parquet` | 784,858 | All postings after cleaning (every country) |
| `processed/us_salaries.parquet` | 17,340 | US postings with an annual salary: the modelling set |

### Columns added or changed during cleaning

| Column | Meaning |
|---|---|
| `job_country` | Original value, except the 21,736 "Sudan" rows with a US location, which are set to United States |
| `country_fixed` | True for the rows above |
| `skills` | `job_skills` parsed from its string form into a list |
| `n_skills` | Length of `skills` (0 for the 14.9% of postings where no skill was extracted) |
| `seniority` | From the job title: entry, junior, mid (default), senior, lead, director |
| `state` | Two-letter US state from the location, if one can be found |
| `region` | US only: West Coast (CA, WA, OR), Northeast (NY to VA, incl. DC and MA), Remote/anywhere, Rest of US |
| `month` | Posting month, `YYYY-MM` |
| `log_salary` | `us_salaries` only: log of `salary_year_avg` |

## Cleaning decisions

1. **"Sudan" rows.** All 21,781 had `search_location = Sudan` but US job locations (Dallas, Albuquerque, "Anywhere"...).
   Rows with a recognisable US location, 99.8% of them, are moved to the US. The 39 with no location or an unparseable
   one are dropped.
2. **Exact duplicates** on title + company + location + timestamp (844) are dropped.
3. **Pay uses US annual salaries only.** India's 582 salaries come almost entirely from one remote-jobs board (Ai-Jobs.net)
   and are US-level figures. Hourly salaries (mostly contract work) are not converted to annual.
4. **Salary outliers:** the bottom and top 0.1% of US annual salaries are trimmed, leaving $35k-$375k.

## Known issues

- Skills are keyword matches. The data can't tell a hard requirement from a passing mention.
- `job_health_insurance` is only filled in for US postings.
- Salaries are advertised figures, usually the midpoint of a posted range.
