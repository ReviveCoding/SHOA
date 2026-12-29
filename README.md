# SHOA

SHOA is a PyTorch adapter for frozen RoBERTa-base. It models interactions among four marked spans and uses them to update the scores and values in the final CLS attention row. The three-class model has 167,445 trainable parameters, including the classifier.

The adapter caches the [attention mass and mean value](MODEL.md#grouped-attention) of each span. A single offset per head can then shift attention between spans while preserving relative token weights within each span. The same classifier scores a pairwise path, a higher-order path and a third path with a learned residual.

[Technical report design (PDF)](docs/SHOA_Technical_Report_Design.pdf) | [LaTeX source, figures and comparison tables (ZIP)](docs/SHOA_Design_Source_and_Comparisons.zip)

## Four-role benchmark

Changing the sign of any one role flips the label. The [benchmark](benchmark/README.md) includes all 16 sign patterns for each context. If one role is hidden, each visible input occurs twice with opposite labels. A deterministic classifier then scores exactly 50%.

We evaluated 13 models trained with six seeds each on 256 original contexts and 576 new ones. SHOA classified all 16 variants correctly in every run for 450 of the 576 new contexts. The table gives means across runs.

| Model | Original accuracy | New accuracy | Original all 16 | New all 16 |
|---|---:|---:|---:|---:|
| SHOA | 92.14% | 89.63% | 90.30% | 87.70% |
| FixedQuery | 92.14% | 89.63% | 90.30% | 87.70% |
| ShiftProduct | 92.71% | 90.55% | 90.36% | 88.43% |
| Symmetric | 92.24% | 89.65% | 90.49% | 87.53% |
| Factor13 | 65.25% | 70.20% | 57.88% | 63.37% |
| TwoHop | 62.56% | 66.58% | 59.18% | 62.50% |

On the new examples, SHOA had significantly higher accuracy than 9 of 12 controls after adjustment for 96 comparisons. Its lead over `TwoHop` was 23.05 percentage points. `ShiftProduct` scored 0.93 points higher than SHOA, a difference the test could not resolve. A separate [two-stage classifier](benchmark/README.md#two-stage-classifier) also solves the task by passing pair products between stages.

[New contexts and controls](results/experiments/README.md#four-role-replay) | [Scores by seed](results/experiments/four_role_scores.csv) | [Paired tests](results/experiments/four_role_contrasts.csv)

## Follow-up experiments

On 4,830 filtered WANLI pairs, retraining with attention updates raised accuracy from 37.81% to 43.48% before path selection (adjusted $p=0.0177$). Entailment recall improved while neutral and contradiction recall fell. The direct projection alone scored 44.00%.

The [language experiments](results/experiments/README.md) trace the effects of the attention update, role order and path selection. In a separate [two-stage experiment](benchmark/RELAY.md), we compared two small networks at several message widths. Applying the nonlinearity before multiplying the pair projections gained 1.93 points of accuracy on average across 2,916 settings but increased log loss.

## Original evaluation

The main experiment used 13 configurations, 22 evaluation splits and six seeds. The table reports selected means on a 0 to 100 scale. `NoPacket` disables the query correction, role messages and auxiliary evidence signal together. Gains use unrounded scores. The last column lists the best of the 12 controls on each split.

| Evaluation | Metric | SHOA | NoPacket | Gain vs NoPacket | Highest control |
|---|---|---:|---:|---:|---|
| Four-way A | Accuracy | 91.67 | 50.00 | +41.67 | 92.07 ShiftProduct |
| Four-way B | Accuracy | 92.61 | 50.00 | +42.61 | 93.36 ShiftProduct |
| Event C | Accuracy | 63.02 | 38.07 | +24.95 | 64.30 FixedQuery |
| Event D | Accuracy | 64.80 | 38.86 | +25.94 | 66.63 FixedQuery |
| Held-out SNLI | Accuracy | 54.91 | 40.05 | +14.87 | 54.80 PairMLP |
| MNLI mismatched | Accuracy | 62.72 | 49.34 | +13.37 | 62.93 Symmetric |
| ANLI | Accuracy | 34.17 | 31.93 | +2.24 | 35.36 SelfAttention |
| RAMS role classification | Macro F1 | 31.28 | 11.06 | +20.22 | 31.72 DotPair |
| MuSiQue paragraph support | Positive F1 | 41.57 | 21.88 | +19.70 | 42.34 Symmetric |
| ContractNLI | Macro F1 | 60.35 | 49.46 | +10.89 | 60.87 FixedQuery |
| SciREX candidate classification | Positive F1 | 60.69 | 63.37 | -2.67 | 63.37 NoPacket |

SHOA outperformed `NoPacket` on 12 of 22 splits, including the five splits introduced in v1.15, after Bonferroni correction for 840 comparisons. The [gains on RAMS, MuSiQue support and MNLI mismatched](results/README.md#comparison-with-nopacket) held across all six seeds. SHOA scored 0.12 points above the best control on held-out SNLI. No split showed a statistically significant advantage over every control.

The adapter configurations shared inputs, training schedules and tensor shapes. The experiments did not measure total training and inference FLOPs or memory traffic at the hardware level.

[Statistical methods](results/README.md) | [All 22 splits](results/v1.15/means.csv) | [Individual runs](results/v1.15/seed_scores.csv) | [Paired comparisons](results/v1.15/comparisons.csv)

## Reproducing the scores

Run these commands from the repository root with Python 3.9 or later.

```bash
python tools/verify_results.py
python benchmark/four_way.py
python benchmark/relay.py
```

The [table checks](tools/verify_results.py) cover 34 result tables and 5,633 comparisons using the standard library. The two benchmarks use NumPy and run on CPU. The first regenerates labels and scores the saved predictions for all 832 four-role contexts. Add `--probe` to fit the two-stage classifier. The [relay benchmark](benchmark/RELAY.md) checks the message widths and recomputes the paired estimate and confidence interval. None of these commands downloads weights or examples.

## Installation

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

The `NoPacket` tests require zero role messages and evidence. Changing the disabled inputs must leave the logits unchanged at each batch position. Across positions, the tests require identical predicted classes and allow for FP32 rounding in the [final linear layer](MODEL.md#numerical-checks).

This example runs a backward pass with random weights.

```python
import torch
from shoa import Adapter, synthetic_inputs

torch.manual_seed(115)
adapter = Adapter.synthetic(C=3, task="nli")
print(sum(p.numel() for p in adapter.parameters() if p.requires_grad))  # 167445
batch = synthetic_inputs(batch=2)
loss = adapter.objective(batch, torch.tensor([0, 1]), torch.ones(2))
loss.backward()
print(float(loss.detach()))
```

To train on text, supply the [encoder weights, span features and two fixed projections](MODEL.md#inputs). The release includes aggregate language results. The original text, checkpoints and individual language predictions remain outside the repository.

[Research history](VERSIONS.md) | [Release notes](CHANGELOG.md)
