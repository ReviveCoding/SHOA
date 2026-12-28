# SHOA · Four-role attention for frozen RoBERTa

SHOA lets four marked spans jointly change where the model attends and what it reads. The adapter learns interactions between roles, adjusts the final CLS attention scores and values, and tracks which decisions the extra interactions fix or break. The three-class model has 167,445 trainable parameters, including the classifier.

[How it works](MODEL.md) · [Replay the benchmark](benchmark/README.md) · [Inspect the evidence](results/README.md) · [Version history](VERSIONS.md) · [Release](https://github.com/ReviveCoding/SHOA/releases/tag/v1.15.0)

## What changes when all four roles matter?

In the synthetic benchmark, flipping any one role reverses the answer. A model that sees any fixed three roles can reach only 50% accuracy. Each held-out context has 16 sign combinations. One mistake is enough to fail the entire context.

| Test | SHOA v1.15 | What it measures |
|---|---:|---|
| Individual decisions | 92.14% | Accuracy over 4,096 examples, averaged across six seeds |
| Complete contexts | 90.30% | All 16 answers correct in 1,387 of 1,536 context–seed pairs |
| Consistency across training runs | 205 of 256 | Contexts solved perfectly by all six seeds |

SHOA outperformed six of the twelve controls on both panels after adjustment for 840 comparisons. A simpler product model rose from 65.25% to 92.71% accuracy when given the same candidate channel shifts as SHOA. The [alignment experiment](benchmark/README.md#why-alignment-matters) shows how much of the result a simpler operator can recover.

On language tasks, SHOA gained 20.22 macro F1 points on RAMS role classification, 19.70 positive-class F1 points on MuSiQue paragraph support and 13.37 accuracy points on MNLI mismatched over a control with the relation pathway disabled. Each gain held across all six seeds and [passed the adjusted paired test](results/README.md#what-the-relation-pathway-contributes). [See the strongest alternative on each task](#results-from-v115).

## What SHOA adds

1. Role-level attention updates. SHOA groups tokens into four roles and background. It uses cached attention from layer 11 to guide the adapter query, then changes the weight and value of each role in layer 12. A score change preserves the relative attention weights within a role.
2. Three predictions from the same weights. A low-order path, a higher-order path and a higher-order path with a residual each make a prediction. Separate training targets record when either richer path corrects an error or overturns a correct answer. This exposes losses introduced by the final selection policy.
3. A controlled test of alignment. We give a product model and a two-stage model the same candidate shifts, then test each again without the shifts. The released predictions let anyone check every sign combination on CPU.

[Adapter equations and related work](MODEL.md#how-a-role-changes-attention) · [PyTorch implementation](shoa/model.py) · [Path-by-path results](results/v1.15/components.csv)

## Verify the results on CPU

From the repository root, run the following with Python 3.9 or later.

```bash
python tools/verify_results.py
```

This standard-library check verifies the aggregate tables for v1.13, v1.14 and v1.15, including the two exploratory width studies. It checks 1,717 reported statistical contrasts across the five comparison families.

With NumPy installed, regenerate the synthetic targets and score the recorded decisions for all 13 configurations. No GPU or downloads are needed for this step.

```bash
python benchmark/four_way.py
```

Add `--probe` to train a separate two-stage diagnostic on CPU. It uses a different optimizer and cost budget. Its results are excluded from the main ranking.

## Use the implementation

In an environment with PyTorch and NumPy, install the package and run the CPU tests.

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

The following synthetic example counts trainable parameters and checks the training path with random weights.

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

For actual inputs, [the model guide](MODEL.md) describes how to supply the backbone parameters, four token groups, two fixed role projections and example descriptors. The random fixture is only a code check.

## Results from v1.15

The main study compared 13 configurations on 22 evaluation panels. The table shows selected six-seed means on a 0–100 scale. NoPacket disables the relation pathway and its linked interventions. The gain uses unrounded means. The last column gives the highest mean among the other 12 configurations on each panel.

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

See [all 22 panels](results/v1.15/means.csv), [per-seed results](results/v1.15/seed_scores.csv) and [paired comparisons](results/v1.15/comparisons.csv).

### Reading the comparisons

- How often did the pathway help? SHOA beat NoPacket on 12 of 22 panels under the study's adjusted paired test. These include all five new panels, with six wins in six seeds on each. NoPacket removes several signals together, so this comparison measures their combined effect.
- Did SHOA beat the strongest alternatives? None of the six prespecified panels established a win over every control. On held-out SNLI, SHOA had the highest mean, just 0.12 points above PairMLP. On SciREX, NoPacket led by 2.67 points.
- Does the benchmark require a single four-way operation? A [two-stage diagnostic](benchmark/README.md#two-stage-diagnostic) also solves the task. The main framework matched inputs, training schedules and tensor shapes within each study. Exact training and inference FLOPs and physical memory traffic remain unverified.

## Release scope

The repository includes portable PyTorch source for the v1.15 adapter, frozen encoder feature extraction, the selection policy, CPU tests, synthetic decisions and aggregate evidence. It does not distribute model checkpoints, pretrained weights, private training infrastructure, or natural-language examples and their per-item outputs. Recomputing the reported summaries is separate from training the original models. Public-corpus training requires independently obtained datasets, feature construction and learned projections.

See [the release notes](CHANGELOG.md) for the scope of this research snapshot.
