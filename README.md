# Explainable credit scoring

Loan default prediction on the Kaggle
[Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) data,
set up the way a bank's risk team would weigh it: a points **scorecard** that a credit officer
can read, against the gradient-boosted trees of the winning Kaggle solutions, two models from
recent papers (**TabM**, a deep ensemble, and an **Explainable Boosting Machine**) and a blend,
judged on the metrics banks use, with the reasons behind every decision.

<p align="center">
  <img src="report/generated/decision.png" width="820"
       alt="Default rate among approved applicants by approval rate, and calibration of predicted PDs, for the scorecard, the EBM and the blend">
</p>

## Results

Test split: 46,127 applicants kept out of training and of every model choice, 8.1% of whom defaulted.

| Model | AUC | 95% interval | Gini | KS | Calibration error |
|---|---:|:---:|---:|---:|---:|
| Scorecard (18 characteristics) | 0.752 | 0.743–0.760 | 0.503 | 0.383 | 0.0026 |
| LightGBM | 0.792 | 0.784–0.800 | 0.584 | 0.440 | 0.0018 |
| XGBoost | 0.793 | 0.786–0.801 | 0.586 | 0.446 | 0.0023 |
| CatBoost | 0.791 | 0.783–0.799 | 0.582 | 0.441 | 0.0025 |
| TabM | 0.788 | 0.781–0.796 | 0.577 | 0.438 | 0.0034 |
| Explainable Boosting Machine | 0.791 | 0.783–0.799 | 0.582 | 0.444 | 0.0027 |
| **Blend** | **0.796** | 0.788–0.803 | **0.592** | **0.450** | **0.0016** |

- The blend gains 8.9 Gini points over the scorecard. If the 80% of applicants with the lowest
  PD are approved, 4.21% of those it approves default, against 4.92% with the scorecard.
- The EBM is as readable as the scorecard: each decision is a sum of one curve per feature,
  plus ten pairs. It gets most of the way there, with an AUC of 0.791 and 4.26% defaults
  among the approved.
- Every decision comes with its four main reasons, read off SHAP values. External credit
  scores head 61% of the blend's refusals. When both refuse an applicant, the EBM gives the
  blend's first reason in 89% of cases. Age is among the reasons for 4% of the blend's
  refusals, which the fairness check will have to weigh.
- Every model is calibrated without post-hoc adjustment: applicants given a 5% PD default
  about 5% of the time.
- The three boosting models are interchangeable. TabM, weaker alone, and the EBM, level with
  CatBoost, weigh as much as each tree model in the blend, because their mistakes differ from
  the trees'.

The method, the statistics and the limits are in the
[results note (PDF)](report/report.pdf).

## Presentation

`slides/` holds one deck per model, made to explain the algorithms to a team: the scorecard,
XGBoost, LightGBM, CatBoost, the EBM, TabM, the blend and the reason codes, plus an overview
of the data and the yardsticks. Each deck goes from an intuition to the mechanics step by step,
worked on this data, then the settings, the results, and the advantages and drawbacks.

- `slides/NN-name.pdf`, the presenter's handbook: each slide on an even page, its speaker
  script on the next (what to say, the key message, the time, the likely question).
- `slides/projection/NN-name.pdf`, the slides alone, to show.

`make slides` redraws the figures and numbers from the saved models (after `make report`) and
rebuilds every deck; the build fails if a number is missing or a slide overflows its page.

## Run it

```bash
make setup     # .venv and dependencies (Python 3.11, CPU-only PyTorch)
make prepare   # Kaggle download, Parquet, features, train / valid / test split
make train     # the seven models, compared on validation and test (about 4 h on 4 cores)
make explain   # SHAP values and reason codes for every test applicant (about 40 min)
make report    # statistics, figures and report/report.pdf
```

The download needs a Kaggle API token in `~/.kaggle/` and the competition
[rules](https://www.kaggle.com/competitions/home-credit-default-risk/rules) accepted once.
`make run` chains every step from the download to the last model. If one model fails,
`python -m credit_scoring.pipeline.step5_train --only <model>` retrains it and reloads the rest;
`--only blend` refits the blend weights on the saved models in a few minutes.

## How it works

**Features.** The six history tables (2.5 GB of CSV, up to 13.6 million rows) are aggregated
to one row per applicant with Polars, in slices of applicants so that the build fits in 8 GB
of RAM. The 179 inputs cover affordability, debt still to repay, credit utilisation, late
payments (how many, how recent, whether still late today), recent demand for credit, refusals
by the lender's own score, the external credit scores, and the interest rate Home Credit
charged on past loans, a feature taken from the winning solution.

**Scorecard.** Each characteristic is cut into at most six bins, each with a monotonic default
rate and at least 5% of applicants, then encoded by its weight of evidence. Characteristics
with an Information Value between 0.02 and 0.8 and a correlation below 0.7 enter a logistic
regression, and any with a coefficient of the wrong sign is dropped. The output is a points
table: 600 points at odds of 50:1, and 20 more points double the odds.

**Challengers.**
- *Gradient-boosted trees:* LightGBM, XGBoost and CatBoost.
- *TabM* (Gorishniy et al., 2025): sixteen perceptrons trained as one network, on rank-gauss
  inputs.
- *Explainable Boosting Machine* (Lou et al., 2013): a sum of one learnt curve per feature and
  ten pairwise terms.

Each is early-stopped on held-out log loss and trained without class weights, which is what
keeps the PDs calibrated. The blend is a weighted sum of the six models' log-odds, the weights
fitted by a logistic regression on the validation split (stacking). Under cross-validation it
beat ensemble selection (Caruana et al., 2004) and an exhaustive grid of weights in 5% steps.
The scorecard gets a negative weight: the other models already carry its information.

**Reasons.** SHAP values split each applicant's log-odds of default into one contribution per
feature, measured from the average applicant. The boosting models get exact TreeSHAP, the EBM
and the scorecard their own additive terms, and TabM integrated gradients. The blend's log-odds
are a weighted sum of its models' log-odds, so its SHAP values are the same weighted sum.
Contributions are summed into 16 reasons, each a family of features that measure one fact
(late or missed payments, debt and income, ...). The four that cost an applicant the most
scorecard points are the reason codes of the decision, in `artifacts/reports/reason_codes.csv`.
They also exposed a flaw in a first EBM: a missing annuity scored -62 log-odds, learnt from
nine applicants who all repaid. An L2 penalty on each boosting step (`reg_lambda: 10`) fixed it
and raised the EBM's test AUC.

**Choices made on purpose.**
- Gender and the weekday and hour of application are never model inputs. Gender is kept for
  the fairness check.
- The split is random, not out-of-time, because the data carry no application dates. Drift
  will be measured on Kaggle's unlabelled applicants instead.
- A feature is kept only if it helps on validation over several random seeds. The winning
  solution's "default rate of the 500 nearest neighbours" did not, and was dropped.

## Code

```
configs/config.yaml     every parameter, commented
src/credit_scoring/
├── pipeline/           the seven steps: download, ingest, features, split, train, explain, report
├── features/           one module per Kaggle table
├── models/             woe, scorecard, boosting, tabm, ebm, neural_net, blend
├── explain/            SHAP values of every model, reason codes
└── evaluation/         metrics and report figures
report/                 results note (LaTeX) and its generated figures
slides/                 one deck per model: src/ (Beamer decks, figures.py, build.py), the PDFs
tests/                  unit tests on small synthetic data
```

The pipeline steps read and write files. Everything else is plain functions, tested on small
tables (`make test`, `make lint`).

## Next

- **Fairness check.** Approval and default rates by age band and gender (kept out of the
  inputs for this), with the share of refusals that cite age.
- **Drift monitoring.** Population stability index of the inputs and of the PDs on Kaggle's
  48,744 unlabelled applicants, the stand-in for new applications.
- **Serving.** A FastAPI service, and a Streamlit app, that return each decision with its
  PD and its four reason codes.
