# Explainable credit scoring

Loan default prediction on the Kaggle
[Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) data,
set up the way a bank's risk team would weigh it: a points **scorecard** that a credit officer
can read, against the **machine-learning challengers** of the winning Kaggle solutions
(LightGBM, XGBoost, CatBoost, a neural network and a blend), judged on the metrics banks use.

<p align="center">
  <img src="report/generated/decision.png" width="820"
       alt="Default rate among approved applicants by approval rate, and calibration of predicted PDs, for the scorecard and the blend">
</p>

## Results

Test split: 46,127 applicants kept out of training and of every model choice, 8.1% of whom defaulted.

| Model | AUC | 95% interval | Gini | KS | Calibration error |
|---|---:|:---:|---:|---:|---:|
| Scorecard (18 characteristics) | 0.750 | 0.742–0.759 | 0.501 | 0.380 | 0.0035 |
| LightGBM | 0.790 | 0.782–0.797 | 0.579 | 0.438 | 0.0017 |
| XGBoost | 0.790 | 0.783–0.798 | 0.581 | 0.438 | 0.0019 |
| CatBoost | 0.791 | 0.783–0.798 | 0.581 | 0.443 | 0.0035 |
| Neural network | 0.774 | 0.766–0.782 | 0.547 | 0.412 | 0.0069 |
| **Blend** | **0.792** | 0.785–0.800 | **0.585** | **0.446** | 0.0032 |

- The blend gains 8.4 Gini points over the scorecard. If the 80% of applicants with the lowest
  PD are approved, 4.25% of those it approves default, against 4.97% with the scorecard.
- Both are calibrated without post-hoc adjustment: applicants given a 5% PD default about 5%
  of the time.
- The three boosting models are interchangeable. The neural network trails them and gets no
  weight in the blend.

The method, the statistics and the limits are in the four-page
[results note (PDF)](report/report.pdf).

## Run it

```bash
make setup     # .venv and dependencies (Python 3.11)
make prepare   # Kaggle download, Parquet, features, train / valid / test split
make train     # the six models, compared on validation and test
make report    # statistics, figures and report/report.pdf
```

The download needs a Kaggle API token in `~/.kaggle/` and the competition
[rules](https://www.kaggle.com/competitions/home-credit-default-risk/rules) accepted once.
`make run` chains every step from the download to the last model.

## How it works

**Features.** The six history tables (2.5 GB of CSV, up to 13.6 million rows) are aggregated
to one row per applicant with Polars, in slices of applicants so that the build fits in 8 GB
of RAM. The 155 inputs cover affordability, credit utilisation, late payments, recent demand
for credit, the external credit scores, and the interest rate Home Credit charged on past
loans, a feature taken from the winning solution.

**Scorecard.** Each characteristic is cut into at most six bins, each with a monotonic default
rate and at least 5% of applicants, then encoded by its weight of evidence. Characteristics
with an Information Value between 0.02 and 0.8 and a correlation below 0.7 enter a logistic
regression, and any with a coefficient of the wrong sign is dropped. The output is a points
table: 600 points at odds of 50:1, and 20 more points double the odds.

**Challengers.** Gradient-boosted trees, and a multi-layer perceptron on rank-gauss inputs.
Each is early-stopped on the validation log loss and trained without class weights, which is
what keeps the PDs calibrated. The blend weights come from ensemble selection on the
validation split (Caruana et al., 2004), so a model that does not help gets none.

**Choices made on purpose.**
- Gender and the weekday and hour of application are never model inputs. Gender is kept for
  the fairness check.
- The split is random, not out-of-time, because the data carry no application dates. Drift
  will be measured on Kaggle's unlabelled applicants instead.

## Code

```
configs/config.yaml     every parameter, commented
src/credit_scoring/
├── pipeline/           the six steps: download, ingest, features, split, train, report
├── features/           one module per Kaggle table
├── models/             woe, scorecard, boosting, neural_net, blend
└── evaluation/         metrics and report figures
report/                 results note (LaTeX) and its generated figures
tests/                  unit tests on small synthetic data
```

The pipeline steps read and write files. Everything else is plain functions, tested on small
tables (`make test`, `make lint`).

## Next

SHAP reason codes for each decision · fairness by age and gender · PSI drift monitoring ·
FastAPI service and Streamlit app.
