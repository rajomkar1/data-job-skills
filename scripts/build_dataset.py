"""Download (if needed) and clean the job postings.

    python scripts/build_dataset.py

Source: https://huggingface.co/datasets/lukebarousse/data_jobs (Apache-2.0), ~230 MB csv.
The raw csv is not committed (GitHub's 100 MB limit); the cleaned parquet files are.
"""
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jobskills.data import POSTINGS_FILE, RAW_FILE, SALARY_FILE, clean, load_raw, salary_table  # noqa: E402

URL = "https://huggingface.co/datasets/lukebarousse/data_jobs/resolve/main/data_jobs.csv"

if __name__ == "__main__":
    if not RAW_FILE.exists():
        RAW_FILE.parent.mkdir(parents=True, exist_ok=True)
        print("downloading", URL)
        urllib.request.urlretrieve(URL, RAW_FILE)
    raw = load_raw()
    print(f"raw postings: {len(raw):,}")
    postings = clean(raw)
    print(f"clean postings: {len(postings):,}  (recovered US rows from the 'Sudan' bug: "
          f"{postings['country_fixed'].sum():,})")
    POSTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    postings.drop(columns=["job_type_skills"]).to_parquet(POSTINGS_FILE, index=False, compression="zstd")
    sal = salary_table(postings)
    sal.to_parquet(SALARY_FILE, index=False, compression="zstd")
    print(f"US salary rows: {len(sal):,}")
