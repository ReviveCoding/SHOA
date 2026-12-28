# SHOA evaluation tables

Run `python tools/verify_results.py` from the repository root with Python 3.9 or newer. The checker uses only the standard library. It verifies SHA-256 digests (after LF normalization), the coverage of each table, paired correct and incorrect counts, gains, and interval and p-value arithmetic. It recomputes v1.15 score means and standard deviations from the six seed scores. The check uses the recorded cluster standard errors. It cannot independently reconstruct those errors or rerun model training from aggregate tables.

| Directory | Panels | Configurations | Contrasts in correction family |
|---|---:|---:|---:|
| v1.13 | 12 | 8 | 280 |
| v1.14 | 19 | 10 | 549 |
| v1.15 | 22 | 13 | 840 |
| v1.15/w8 | 2 | 5 | 24 |
| v1.15/w32 | 2 | 5 | 24 |

The main v1.15 run uses width 16. The width 8 and 32 runs are exploratory analyses of the two synthetic cross panels. Each has its own correction family. A panel is one evaluation split. Some panels share the same fitted model. Counts of panels or seeds should never be treated as counts of independent datasets.

## What the relation pathway contributes

Across 22 panels, SHOA recorded 12 statistically supported gains over NoPacket under the main study's adjusted paired test. The four language results below all favored SHOA in six of six seeds. Each interval covers the gain in points on a 0–100 scale, calculated before rounding.

| Evaluation | Metric | Gain vs NoPacket | Simultaneous 95% interval | Adjusted p |
|---|---|---:|---:|---:|
| RAMS, supplied spans | Macro F1 | +20.22 | [6.25, 34.18] | 0.0082 |
| MuSiQue, paragraph support | Positive F1 | +19.70 | [9.20, 30.19] | 0.0023 |
| Held-out SNLI | Accuracy | +14.87 | [4.62, 25.11] | 0.0081 |
| MNLI mismatched | Accuracy | +13.37 | [3.49, 23.26] | 0.0114 |

NoPacket switches off the query correction, outgoing role messages and auxiliary evidence signal together. It retains the frozen encoder and classification machinery. A gain measures the combined effect of these changes. The [full table](v1.15/comparisons.csv) includes the other controls, for which the effect sizes can be much smaller.

On each synthetic four-role panel, SHOA had a positive simultaneous lower bound against NoPacket, SelfAttention, DotPair, PairMLP, Cubic and TwoHopShift. These names refer to specific configurations of the shared adapter. ShiftProduct had the highest mean on both panels. See [the alignment controls](../benchmark/README.md#why-alignment-matters).

## Reading the CSVs

- `means.csv` contains the primary score, sample standard deviation across seeds, accuracy, negative log likelihood (NLL, natural logs), and the fraction of groups where every answer was correct. A panel identifier joins `task` and `split` with an underscore. The label frequencies and modal scores use evaluation labels and serve only as descriptive references.
- `comparisons.csv` contains SHOA against each other configuration on each available metric. Positive gain favors SHOA, with the subtraction reversed for NLL. Multiply differences in accuracy or F1 by 100 for points. The columns `fixed`, `damaged`, `both_right` and `both_wrong` count paired decisions across seeds. Their difference measures accuracy changes, even on F1 rows.
- `seed_scores.csv` in the three v1.15 directories records one row per split, configuration and seed. The reported score is the primary metric. Thresholds were selected on development data where applicable.
- `v1.15/components.csv` retains matched SHOA and TwoHop pathway statistics from the main run. The pathways are low order, base high order, high order with residuals and the final policy output. The columns with suffix `_score` use the panel metric. Columns named `low`, `mid`, `high` and `final` count correct answers. The `cross` prefix in this table measures the transition from mid to high on any task. These are shared-weight pathway diagnostics.
- `SHA256SUMS` lists all 14 published CSVs. Only aggregate data are included. Version-specific panels with similar names can use different examples, especially the two cross panels.

## Scope of the comparison

The six confirmatory v1.15 panels are cross A/B, MNLI, ANLI, held-out SNLI (`newnli`) and ContractNLI. The five new evaluation panels are cross A/B, event C/D and held-out SNLI. These two sets answer different questions. Cross uses 16 sign combinations for each of 128 synthetic contexts per panel. Event C/D use 36 items per context across 48 contexts each. The new SNLI panel uses a filtered validation split from the existing corpus.

Accuracy is the primary score except for RAMS and ContractNLI (macro F1), SciREX and MuSiQue paragraph support (positive-class F1). RAMS measures role classification with supplied spans. SciREX classifies supplied candidates. MuSiQue measures answerability and supporting paragraphs separately. XNLI uses English examples. These task variants use their own preprocessing and evaluation conditions.

Each run compares operators in a common framework. NoPacket disables multiple interventions. Its contrast measures their combined contribution. FixedQuery and SHOA have identical final cross predictions in v1.15. Outside cross, ShiftProduct duplicates Factor13 and TwoHopShift duplicates TwoHop. Counts of configurations therefore exceed the number of distinct functions on some panels.

## Inference and limits

The analysis adds the estimated variance of paired seed differences to a paired leave-one-group-out jackknife variance on the seed mean. This approximation can count some interaction variance twice. The two-sided t calculation uses five degrees of freedom. Bonferroni adjustment covers all contrasts and endpoints within each run. The checker evaluates the t tail from its closed form and checks both simultaneous bounds. An untestable contrast gets unbounded limits. The seed-only sign test is a separate sensitivity diagnostic.

On the main v1.15 grid, 22 of 264 primary contrasts have positive simultaneous lower limits. No panel shows a statistically supported win over every competing configuration. A small observed gap does not establish equivalence. Hardware-level equality of FLOPs or memory traffic was not certified.
