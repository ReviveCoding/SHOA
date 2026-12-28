# SHOA

SHOA is a PyTorch adapter for frozen RoBERTa-base. It uses interactions among four marked spans to modify the CLS attention scores and values in the final layer. The three-class model has 167,445 trainable parameters, including the classifier.

The [adapter](MODEL.md) pools attention over each span and the surrounding text. The same classifier scores three paths for each input. The first uses pairwise interactions, the second adds higher-order terms and the third includes a learned residual. The [per-path counts](results/v1.15/components.csv) show how often each change corrects an error or introduces one.

## Four-role benchmark

Each context has 16 variants. Reversing the sign of any one role flips the label. A model with access to only three fixed roles can get at most eight variants right.

SHOA averaged 92.14% accuracy over 4,096 held-out examples. It classified all 16 variants correctly in 90.30% of contexts across six training seeds. For 205 of the 256 distinct contexts, all six runs got every variant right.

A simple product of corresponding channels scored 65.25%. Allowing one-channel shifts in either direction raised its accuracy by 27.47 percentage points to 92.71%, slightly above SHOA. The [benchmark](benchmark/README.md) includes both versions and a separate two-stage classifier.

## Results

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

SHOA outperformed `NoPacket` on 12 of 22 splits, including all five new splits, after Bonferroni correction for 840 comparisons. The [gains on RAMS, MuSiQue support and MNLI mismatched](results/README.md#comparison-with-nopacket) held across all six seeds. SHOA scored 0.12 points above the best control on held-out SNLI. No split showed a statistically significant advantage over every control.

The models shared inputs, training schedules and tensor shapes. The experiments did not measure total training and inference FLOPs or memory traffic at the hardware level.

[Statistical methods](results/README.md) | [All 22 splits](results/v1.15/means.csv) | [Individual runs](results/v1.15/seed_scores.csv) | [Paired comparisons](results/v1.15/comparisons.csv)

## Reproducing the scores

Run these commands from the repository root with Python 3.9 or later.

```bash
python tools/verify_results.py
python benchmark/four_way.py
```

The first command checks 1,717 comparisons from v1.13 through v1.15 using the standard library. The second uses NumPy to regenerate the synthetic labels and score the saved predictions. Both run on CPU without downloading weights or data. Add `--probe` to the second command to fit the two-stage classifier.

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

The repository includes aggregate scores for language tasks. Training requires external datasets, RoBERTa weights, span extraction rules and two fixed projections. [MODEL.md](MODEL.md#inputs) describes the inputs. The release excludes trained checkpoints and individual language predictions.

[Research history](VERSIONS.md) | [Release notes](CHANGELOG.md)
