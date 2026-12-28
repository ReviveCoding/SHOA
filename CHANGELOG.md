# SHOA v1.15.0

First public research release of the v1.15 implementation and evidence.

- Portable PyTorch adapter, frozen RoBERTa-base feature extraction, three-path training objective and NumPy selection policy.
- Thirteen operator settings, six-seed comparisons on 22 evaluation panels and two exploratory width studies.
- A synthetic four-role generator and binary decisions for replaying 4,096 examples per seed and configuration. SHOA reached 92.14% accuracy and 90.30% exact-context accuracy. ShiftProduct reached 92.71% and 90.36%.
- Aggregate tables for v1.13 through v1.15, a standard-library results checker and six CPU tests.

SHOA improved on the relation-disabled control on all five new panels after the study's multiple-comparison adjustment. None of the six prespecified panels established superiority over every control. Physical FLOPs and memory-traffic equality were not verified.

Run `python tools/verify_results.py` to check the published tables, then `python benchmark/four_way.py` with NumPy to replay the synthetic evaluation. See the repository README for setup, model inputs and limitations.

The source bundle includes code, documentation, synthetic decisions and aggregate scores. It excludes trained weights, original text datasets, per-item natural-language predictions and machine-specific scripts.
