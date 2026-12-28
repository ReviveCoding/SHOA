# Four-role benchmark

From the repository root, run the scoring script with Python and NumPy.

```bash
python benchmark/four_way.py
```

The script regenerates the labels, decodes the [saved predictions](predictions.csv) and checks accuracy and exact-context accuracy against the [run log](../results/v1.15/seed_scores.csv). It covers 156 runs across two splits, 13 configurations and six seeds. It requires no model weights.

## Task

A context consists of four independent vectors of length ten. Multiplying each vector by either +1 or -1 gives 16 examples, eight per class. Splits A and B each contain 128 held-out contexts. Split B varies the scale across channels. All splits use the same labeling function.

With labels encoded as $-1$ and $+1$, let $c$ denote the label for the all-positive sign pattern. The label for any pattern $s$ is

```math
y(s) = c\,s_1 s_2 s_3 s_4,\qquad s_j\in\{-1,+1\}.
```

If one role is hidden, each visible input occurs twice with opposite labels. Accuracy is then limited to 50%. More generally, any sum of functions that each depend on at most three signs is orthogonal to the four-sign product over the full set of 16 combinations. No fixed threshold on that sum can classify all 16 examples correctly. A two-stage model can still multiply two pair products.

## Channel alignment

The target combines two products. One multiplies corresponding channels across all four roles. The other shifts roles two and four by one channel in opposite directions before multiplying.

`Factor13` uses corresponding channels. `ShiftProduct` also uses both circular shifts, one of which matches the target. Accuracy rose by 27.47 percentage points on average, with a gain in all 12 paired runs. This comparison is descriptive.

| Operator | Accuracy | All 16 correct |
|---|---:|---:|
| Factor13 | 65.25% | 57.88% |
| ShiftProduct | 92.71% | 90.36% |
| SHOA | 92.14% | 90.30% |
| FixedQuery | 92.14% | 90.30% |
| Symmetric | 92.24% | 90.49% |
| TwoHop | 62.56% | 59.18% |
| TwoHopShift | 50.00% | 0.00% |

The last column reports exact-context accuracy. A context counts as correct only if all 16 predictions match the labels. SHOA met that criterion in 1,387 of 1,536 evaluations. All six runs classified every variant correctly for 205 of the 256 distinct contexts.

## Two-stage classifier

```bash
python benchmark/four_way.py --probe
```

The first stage sends 30 FP32 pair products, ten per shift, to the second stage. This takes 120 bytes per example. The second stage combines them with products of the remaining two roles and fits a linear classifier.

The classifier reached 92.19% on A and 95.31% on B. Its optimizer and computational cost differ from those of the models in the table. The result shows that a two-stage model can solve the task even though `TwoHopShift` scored 50%.

## Prediction format

Each row of `predictions.csv` identifies one split, configuration and seed. The hexadecimal field stores 128 two-byte masks in ascending order of signed context ID. Each ID is an eight-byte BLAKE2b digest interpreted as a signed little-endian integer.

Each mask contains one prediction per bit. The bit index encodes the signs of the four first-channel values, with role one in the least significant position. A set bit represents class 1. The script checks the ordering and label parity before scoring.

`fourth_order_energy` sums the squared fourth-order Walsh coefficients of the decision margins across contexts. `total_energy` sums the within-context population variances. Their ratio is undefined when the denominator is zero. Recomputing these columns requires the original margins.
