# Four-role evaluation

Run `python benchmark/four_way.py` at the repository root with NumPy. The program regenerates targets from the original seeds, reconstructs the order of the sign combinations, decodes binary predictions, and checks all 156 scores against the six-seed tables. It reads no model weights. The optional `--probe` flag fits the separate linear diagnostic.

## Task

Each context starts with four independent ten-channel vectors. Each vector is multiplied by a sign. The 16 possible sign assignments give 16 examples per context, with eight positive and eight negative labels. Panel B also varies the scales across channels. Each panel has 128 new contexts. Training and testing share a generating function.

For a fixed context the target sign has the form

```math
y(s) = c\,s_1 s_2 s_3 s_4,\qquad s_j\in\{-1,+1\}.
```

Removing any one role leaves two indistinguishable examples with opposite labels. A predictor observing any fixed set of three roles is therefore limited to 50% accuracy. A real-valued decision score that is a sum of functions of at most three signs has zero inner product with the four-sign product. Such a score cannot classify all 16 examples correctly at a fixed threshold. A composition of two pairwise stages can still express the four-way product.

## Stored predictions

Each row of [predictions.csv](predictions.csv) corresponds to one panel, configuration and seed. The hexadecimal field encodes 128 successive two-byte masks in increasing signed context ID order. Within a mask, bit number 0 through 15 is the sign pattern of the first channel in each role, with the first role as the least significant bit. A set bit denotes prediction 1.

The generator verifies the group ordering and target parity before scoring. The original context ID is a signed little-endian eight-byte BLAKE2b digest of the corresponding identifier. The synthetic generator uses a shared set of candidate channel shifts containing the true shift. The reported task tests composition under that prior.

| Configuration | Accuracy | All 16 correct |
|---|---:|---:|
| SHOA | 92.14% | 90.30% |
| ShiftProduct | 92.71% | 90.36% |
| FixedQuery | 92.14% | 90.30% |
| Symmetric | 92.24% | 90.49% |
| TwoHop | 62.56% | 59.18% |

SHOA solved 1,387 of 1,536 context–seed pairs. Of the 256 distinct contexts, 205 were solved by every seed. The same test examples recur across seeds.

The energy columns store two derived scalar summaries of the decision margin per run. The first is the sum over contexts of the squared fourth-order Walsh coefficient. The second is the sum of within-context population variances. Ratios with zero denominator are undefined. These summaries are descriptive. Their values cannot be independently recovered from binary decisions alone.

## Two-stage diagnostic

The first stage forwards 30 float32 pair products using three circular shifts, or 120 bytes per example. The second stage combines this message with the other two roles and fits a linear classifier. On the original splits it reaches 92.19% on A and 95.31% on B. Different optimization and computation costs prevent a direct budget-matched ranking. This construction shows why a successful four-role classifier alone cannot establish a separation from all two-stage models.
