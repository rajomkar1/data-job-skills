.PHONY: install test lint data analysis notebooks app all

install:
	pip install -r requirements.txt
	pip install -e .

test:
	python -m pytest -q

lint:
	ruff check src scripts tests app

data:
	python scripts/build_dataset.py

analysis:
	python scripts/run_analysis.py

notebooks:
	cd notebooks && for n in 0*.ipynb; do jupyter nbconvert --to notebook --execute --inplace $$n; done

app:
	streamlit run app/streamlit_app.py

all: data analysis test
