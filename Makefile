# One command per pipeline step. `make help` lists them.

PYTHON      := .venv/bin/python
PYTHON_BASE ?= python3.11
STEP        := $(PYTHON) -m credit_scoring.pipeline

.PHONY: help setup data ingest features split prepare train report run dashboard test lint format

help:  ## List the available commands
	@grep -E '^[a-z-]+:.*## ' Makefile | awk 'BEGIN {FS = ":.*## "}; {printf "  make %-10s %s\n", $$1, $$2}'

setup:  ## Create .venv and install the project
	$(PYTHON_BASE) -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

# --- Pipeline steps ------------------------------------------------------------
data:  ## 1. Download the Kaggle data into data/raw
	$(STEP).step1_download

ingest:  ## 2. Convert the CSVs to Parquet (data/interim)
	$(STEP).step2_ingest

features:  ## 3. Build one row of features per applicant (data/processed)
	$(STEP).step3_features

split:  ## 4. Stratified train / valid / test split
	$(STEP).step4_split

prepare: data ingest features split  ## Steps 1-4 in one go

train:  ## 5. Train the scorecard and the challengers, compare on valid and test
	$(STEP).step5_train

report:  ## 6. Figures and numbers of the results report, then report/report.pdf
	$(STEP).step6_report
	cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error -quiet report.tex

# --- Full run with the live dashboard -------------------------------------------
run:  ## Steps 1-5 as one fresh run (follow it with ./run.sh)
	$(PYTHON) -m credit_scoring.tracking new-run
	$(STEP).step1_download --wait-minutes 120
	$(STEP).step2_ingest
	$(STEP).step3_features
	$(STEP).step4_split
	$(STEP).step5_train

dashboard:  ## Live training dashboard on http://127.0.0.1:8050 (foreground)
	$(PYTHON) -m credit_scoring.dashboard

# --- Quality ----------------------------------------------------------------------
test:  ## Run the unit tests
	$(PYTHON) -m pytest

lint:  ## Check code style and common mistakes
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests

format:  ## Reformat the code
	$(PYTHON) -m ruff format src tests
	$(PYTHON) -m ruff check --fix src tests
