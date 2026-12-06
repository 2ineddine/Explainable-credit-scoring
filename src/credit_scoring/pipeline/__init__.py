"""The six pipeline steps, in the order `make run` and `make report` execute them.

    step1_download   Kaggle archive          -> data/raw        (CSV)
    step2_ingest     data/raw                -> data/interim    (Parquet)
    step3_features   data/interim            -> data/processed  (one row per applicant)
    step4_split      features                -> data/processed/splits.parquet
    step5_train      features + splits       -> artifacts/models, artifacts/reports
    step6_report     models + splits         -> report/generated (figures, numbers)

Each step is a small script (python -m credit_scoring.pipeline.<step>): it reads its
inputs, calls the library code (features, models, evaluation), writes its outputs and
reports its progress to the dashboard.
"""
