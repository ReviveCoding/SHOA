# Evaluation results

The [follow-up studies](experiments/README.md) cover attention, role order, two-stage computation and path selection. The tables below describe the original experiments.

Run `python tools/verify_results.py` from the repository root with Python 3.9 or later. The script checks the [hashes](SHA256SUMS) of all 34 tables after normalizing line endings. For the 14 original tables it verifies paired counts, differences, confidence limits and p-values, including the means and standard deviations of the v1.15 runs.

Each row below is a separate family for multiple testing. The main v1.15 experiment used width 16. The exploratory runs at widths 8 and 32 covered only the two synthetic four-role splits.

| Directory | Splits | Configurations | Comparisons per family |
|---|---:|---:|---:|
| v1.13 | 12 | 8 | 280 |
| v1.14 | 19 | 10 | 549 |
| v1.15 | 22 | 13 | 840 |
| v1.15/w8 | 2 | 5 | 24 |
| v1.15/w32 | 2 | 5 | 24 |

## Comparison with NoPacket

`NoPacket` retains the frozen encoder and classifier but disables the query correction, role messages and auxiliary evidence signal. The comparison therefore estimates their combined effect.

SHOA scored significantly higher on 12 of the 22 splits after adjustment for 840 comparisons. On the four language tasks below, the gain was positive for all six seeds. Intervals and differences use the unrounded scores, in points on a 0 to 100 scale.

| Evaluation | Metric | Gain vs NoPacket | Simultaneous 95% interval | Adjusted p |
|---|---|---:|---:|---:|
| RAMS, supplied spans | Macro F1 | +20.22 | [6.25, 34.18] | 0.0082 |
| MuSiQue, paragraph support | Positive F1 | +19.70 | [9.20, 30.19] | 0.0023 |
| Held-out SNLI | Accuracy | +14.87 | [4.62, 25.11] | 0.0081 |
| MNLI mismatched | Accuracy | +13.37 | [3.49, 23.26] | 0.0114 |

## Other controls

Across all 264 comparisons of the primary metric, 22 simultaneous intervals lay entirely above zero. Twelve involved `NoPacket`. The other ten came from the two [four-role splits](../benchmark/README.md#channel-alignment), where SHOA also outperformed `SelfAttention`, `DotPair`, `PairMLP`, `Cubic` and `TwoHopShift`. `ShiftProduct` had the highest mean on both splits.

The [paired results](v1.15/comparisons.csv) compare configurations of the same adapter. On the four-role task, `FixedQuery` and SHOA made identical predictions. Elsewhere, `ShiftProduct` duplicates `Factor13` and `TwoHopShift` duplicates `TwoHop`. No split established superiority over every control. Small differences alone cannot establish equivalence.

## Evaluation splits

The `panel` field identifies an evaluation split. Some splits share a fitted model, and all six seeds reuse the test examples.

| Set | Splits |
|---|---|
| Prespecified primary evaluations | Four-role A and B, MNLI, ANLI, held-out SNLI and ContractNLI |
| New evaluations in v1.15 | Four-role A and B, event C and D, held-out SNLI |

Each four-role split (`cross`) contains 128 contexts with 16 variants each. Each new event split contains 48 contexts with 36 items each. Held-out SNLI (`newnli`) uses a filtered subset of the validation corpus. XNLI uses English examples.

The primary metric is accuracy except on RAMS and ContractNLI (macro F1), SciREX and MuSiQue support (positive-class F1). RAMS supplies the spans for role classification. SciREX supplies the candidates. MuSiQue answerability and paragraph support are separate evaluations.

## File formats

- [means.csv](v1.15/means.csv) reports the primary score, sample standard deviation across seeds, accuracy, negative log likelihood (NLL, natural logs) and the fraction of groups with every answer correct. The modal baselines use evaluation labels for reference.
- [comparisons.csv](v1.15/comparisons.csv) pairs SHOA with each control. Positive gains favor SHOA, so subtraction reverses for NLL. Multiply accuracy and F1 differences by 100 to convert them to points. The counts `fixed`, `damaged`, `both_right` and `both_wrong` refer to individual predictions. On F1 rows, `fixed - damaged` still gives the change in the number of correct predictions.
- [seed_scores.csv](v1.15/seed_scores.csv) records one primary score per split, configuration and seed. All three v1.15 directories include this file. Where applicable, thresholds came from development data.
- [components.csv](v1.15/components.csv) compares the paths within SHOA and TwoHop using shared weights. The columns `low`, `mid`, `high` and `final` count correct predictions from the pairwise path, higher-order path, residual path and selection rule. Columns ending in `_score` report the task metric. The prefix `cross_` denotes the change from `mid` to `high` on any task.

## Statistical method

The variance estimate adds the variance of the mean paired difference across seeds to a paired leave-one-group-out jackknife variance of the seed average. This approximation may count part of the interaction variance twice. The script uses the recorded group standard errors. The aggregate files lack the individual observations needed to reconstruct them.

The two-sided t test uses five degrees of freedom. Bonferroni adjustment covers all controls, splits and metrics within each family. Untestable comparisons have unbounded intervals. The sign test over seeds provides a separate sensitivity check.
