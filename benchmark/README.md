# Four-role benchmark

From the repository root, run the scoring script with Python and NumPy.

```bash
python benchmark/four_way.py
```

The script regenerates the labels, decodes the [original predictions](predictions.csv) and checks the scores against the [run log](../results/v1.15/seed_scores.csv). It also scores the [new predictions](replay_masks.csv) and recomputes standard errors for 96 comparisons. It requires no model weights.

The [checkpoint replay](../results/experiments/README.md#four-role-replay) tests the same 78 models on 576 additional contexts. The separate [relay experiment](RELAY.md) varies how much information passes between stages and where the network applies its nonlinearity.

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

The three new panels in `replay_masks.csv` each contain 192 contexts in generator order. Bit positions follow the lexicographic order of the four sign multipliers, starting at $(-1,-1,-1,-1)$ with the fourth sign varying fastest. The first prediction occupies the low bit of the first byte. `HiddenD` records what the SHOA checkpoint predicted when the fourth role's varying features were zeroed. Its role identifier remained in place.
