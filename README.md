# SHOA

**Aligned higher-order interactions in Transformer attention**

SHOA combines four role representations and feeds their interactions into a frozen RoBERTa-base model. This release asks when that extra information helps, and whether simpler operators can do the same work.

On 256 new synthetic contexts, SHOA reached **92.14% accuracy** and solved **90.30% of contexts** across six seeds. Solving a context requires all 16 sign combinations to be correct. An aligned product control reached 92.71% accuracy. The experiment demonstrates four-way behavior, while leaving open which architecture is best for it.

[Reproduce the synthetic evaluation](benchmark/README.md) · [Inspect the results](results/README.md) · [Use the adapter](MODEL.md) · [Version history](VERSIONS.md)

## Start with the evidence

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

The following synthetic example checks the training path with random weights.

```python
import torch
from shoa import Adapter, synthetic_inputs

torch.manual_seed(115)
adapter = Adapter.synthetic(C=3, task="nli")
batch = synthetic_inputs(batch=2)
loss = adapter.objective(batch, torch.tensor([0, 1]), torch.ones(2))
loss.backward()
print(float(loss.detach()))
```

For actual inputs, [the model guide](MODEL.md) describes how to supply the backbone parameters, four token groups, two fixed role projections and example descriptors. The random fixture is only a code check.

## Results from v1.15

The main study compares 13 operator settings in a shared framework. Each training task uses a separate fit. The table shows six-seed means on a 0–100 scale. NoPacket disables the relation pathway and linked interventions. The last column shows the highest mean among the other configurations on each panel.

| Evaluation | Metric | SHOA | NoPacket | Highest control |
|---|---|---:|---:|---|
| Four-way A | Accuracy | 91.67 | 50.00 | 92.07 ShiftProduct |
| Four-way B | Accuracy | 92.61 | 50.00 | 93.36 ShiftProduct |
| Event C | Accuracy | 63.02 | 38.07 | 64.30 FixedQuery |
| Event D | Accuracy | 64.80 | 38.86 | 66.63 FixedQuery |
| Held-out SNLI | Accuracy | 54.91 | 40.05 | 54.80 PairMLP |
| MNLI mismatched | Accuracy | 62.72 | 49.34 | 62.93 Symmetric |
| ANLI | Accuracy | 34.17 | 31.93 | 35.36 SelfAttention |
| RAMS role classification | Macro F1 | 31.28 | 11.06 | 31.72 DotPair |
| MuSiQue paragraph support | Positive F1 | 41.57 | 21.88 | 42.34 Symmetric |
| ContractNLI | Macro F1 | 60.35 | 49.46 | 60.87 FixedQuery |
| SciREX candidate classification | Positive F1 | 60.69 | 63.37 | 63.37 NoPacket |

See [all 22 panels](results/v1.15/means.csv), [per-seed results](results/v1.15/seed_scores.csv) and [paired comparisons](results/v1.15/comparisons.csv).

### What the controls show

- The five new panels were four-way A/B, event C/D and filtered SNLI. SHOA beat NoPacket in all six seeds on each panel. Each difference passed the main study's approximate paired test with Bonferroni correction over 840 contrasts. This comparison measures the combined contribution of several interventions.
- The six prespecified primary panels used a stronger criterion. None established a simultaneous win over every control. The strongest controls varied by task. On SciREX, disabling the relation pathway gave the highest mean.
- The signed four-role test admits a two-stage solution. A high score on this task establishes sensitivity to the joint inputs without proving that a single computation stage is necessary.
- The framework matched inputs, training schedules and tensor shapes within each study. Hardware-counter equality of training and inference FLOPs and physical memory traffic remains unverified.

## Release scope

The repository includes portable PyTorch source for the v1.15 adapter, frozen encoder feature extraction, the selection policy, CPU tests, synthetic decisions and aggregate evidence. It does not distribute model checkpoints, pretrained weights, private training infrastructure, or natural-language examples and their per-item outputs. Recomputing the reported summaries is separate from training the original models. Public-corpus training requires independently obtained datasets, feature construction and learned projections.

See [the release notes](CHANGELOG.md) for the scope of this research snapshot.
