"""Reference pickles, bootstrapped MIA scores, extraction scores and leakage gains (paper Sec. 3, Appx. D/F).

The command modules are CPU-only CLIs run from the repository root:

    prepare_reference_losses  INFORMIA_ROOT CSVs -> RESULTS_ROOT/<method>/reference_pii_losses/<model>/<dataset>.pkl
    evaluate_mia              pickles -> privasis_<score>_<N>refs_raw.csv and its *_<baseline>_fn_raw.csv transfer CSV
    detection_rates           pickles -> per-PII-type detection rates in mia_detection.yaml's layout
    extraction_records        EXTRACTION_ROOT JSON -> one scored parquet per attacked model
    extraction_gain           scored parquets -> extractability gain with intervals (Tab. 16) and per-type rates

Shared by them: ``reference_pickles`` (the pickles' layout and readers) and ``metrics`` (ROC scores).

``src.edit_regen.visualization`` reads the CSVs and parquets as they are written here.
"""
