# SHOA

SHOA is a PyTorch adapter for frozen RoBERTa-base. It models interactions among four marked spans and uses them to update the scores and values in the final CLS attention row. The three-class model has 167,445 trainable parameters, including the classifier.

[Trained adapters and inference](CHECKPOINTS.md) | [Technical report design (PDF)](docs/SHOA_Technical_Report_Design.pdf) | [LaTeX source, figures and comparison tables (ZIP)](docs/SHOA_Design_Source_and_Comparisons.zip)

[Architecture](#architecture) · [Language results](#natural-language-inference) · [Four-role benchmark](#four-role-benchmark) · [Reproduce the scores](#reproducing-the-scores) · [Installation](#installation)

## Key results

- SHOA ranked first by mean accuracy among 13 adapters on both [SNLI splits](#natural-language-inference). Its 56.79% test accuracy exceeded a frozen RoBERTa-base linear probe by 13.60 percentage points and XGBoost by 9.94.
- In [exploratory ablations](#attention-ablations), retraining with attention updates raised accuracy by 12.57 points on MNLI mismatched and 15.04 on English XNLI. Both variants excluded the direct projection and auxiliary evidence.
- On 9,216 new [four-role examples](#four-role-benchmark), SHOA scored 89.63% against 66.58% for the two-stage `TwoHop` control. It led 9 of 12 controls on both accuracy measures after correction for 96 tests.
- Across [22 evaluation splits](#original-evaluation), SHOA finished within two points of the leader on 20. Its largest gap, 2.67 points, was the smallest among the 13 configurations.
- We proved a [tight bound on message width](#minimum-message-width). For ten channels and a unit shift, choosing a different pair of roles reduces the minimum for exact score recovery from 19 real values to 10.

## Architecture

For sentence inference, RoBERTa encodes the sentence pair and four appended spans around candidate predicates. SHOA uses cached statistics from the penultimate block to correct the query. In the final block, a message from each span adjusts how much attention it receives and the value it contributes.

```mermaid
flowchart LR
    R["Frozen RoBERTa-base"] --> Q["Query and four roles"]
    Q --> P["Three interaction paths"]
    P --> A["CLS score and value updates"]
    P --> D["Direct projection"]
    R -->|Cached attention| A
    A --> C["Shared classifier"]
    D --> C
```

The shared classifier scores each path separately. A [selection rule](shoa/policy.py) fitted on development data combines their logits. The direct projection gives each path a second route to the classifier. The attention ablation switches that route off.

## Technical contributions

- [Grouped attention](MODEL.md#grouped-attention). SHOA caches the log attention mass and weighted mean value of four spans and the background for each head. A shared score offset preserves relative token weights within a span. When tokens in each group also share a value offset, the grouped calculation exactly reproduces the token-level update in real arithmetic.
- [Query-dependent interactions](MODEL.md#forward-pass). The first path uses a pairwise term. The second uses the query to weight two-, three- and four-way products. The third adds a nonlinear residual. At width 16, the three paths together send [384 bytes of FP16 role messages](MODEL.md#experimental-settings) per example.
- [Error analysis](results/experiments/README.md#e4-path-selection). The loss tracks when higher-order paths correct or overturn a pairwise prediction. On six inference splits, the residual added 756 correct decisions before selection and the net gain fell to 27 after selection. Even with the correct label available to choose weights, no convex mixture of the three paths’ logits could fix 95,173 of the 107,013 remaining errors.

[Adapter code](shoa/model.py) · [Training objective](MODEL.md#prediction-and-selection) · [Role-order experiment](results/experiments/README.md#e2-role-order) · [Related work](MODEL.md#related-work)

## Natural language inference

We trained the inference adapter on MNLI and ANLI. The table compares its six-run mean accuracy with a linear probe on frozen RoBERTa-base and XGBoost on observed features. Gains are percentage points (pp) calculated from unrounded scores.

| Evaluation | Pairs | Linear probe | XGBoost | SHOA | vs. linear | vs. XGBoost |
|---|---:|---:|---:|---:|---:|---:|
| SNLI test | 9,761 | 43.19% | 46.85% | 56.79% | +13.60 | +9.94 |
| SNLI validation holdout | 7,763 | 40.26% | 46.43% | 54.91% | +14.66 | +8.49 |
| MNLI mismatched | 9,832 | 53.79% | 58.67% | 62.72% | +8.92 | +4.05 |
| XNLI English | 4,996 | 53.70% | 55.48% | 64.18% | +10.48 | +8.69 |

Each SHOA run beat both classifiers on all four splits. All eight differences passed Bonferroni correction for 36 comparisons. The tests condition on a single fit of each baseline. The classifiers differ in feature access and training cost.

Across these splits, both classifiers missed 9,928 pairs. All six SHOA runs correctly classified the same 1,312 of them. On the filtered SNLI validation set, contradiction recall reached 52.07%, compared with 20.28% for the linear probe and 12.12% for XGBoost.

Within the 13 adapters, SHOA led the runner-up, `PairMLP`, by 0.16 pp on SNLI test and 0.12 pp on the validation holdout. Neither lead was statistically significant. SHOA ranked second on MNLI mismatched and English XNLI.

[All classifier comparisons](results/experiments/classifiers.csv) · [Shared errors](results/experiments/classifier_overlap.csv) · [Class recall](results/experiments/class_recall.csv) · [Adapter means](results/v1.15/means.csv)

## Attention ablations

We retrained all 16 combinations of four connections. To isolate the attention pathway, we switched query correction, score offsets and value updates on together (`T1110`) or off together (`T0000`). Both variants disabled the direct projection and auxiliary evidence.

| Evaluation | Output | Updates off | Updates on | Gain | Adjusted p |
|---|---|---:|---:|---:|---:|
| WANLI, filtered | Accuracy before selection | 37.81% | 43.48% | +5.67 pp | 0.0177 |
| MNLI mismatched | Final accuracy | 49.34% | 61.92% | +12.57 pp | 0.0438 |
| XNLI English | Final accuracy | 48.46% | 63.49% | +15.04 pp | 0.0191 |
| MuSiQue-Full support | Final positive-class F1 | 21.88 | 41.92 | +20.04 | 0.0381 |

All six seeds improved on each row. The prespecified WANLI comparison used 4,830 filtered pairs and a four-test correction. The other three comparisons are exploratory and use a Bonferroni correction for 3,616 tests.

On WANLI, entailment recall improved while neutral and contradiction recall fell. Direct projection alone reached 44.00% before selection. Its 0.52 pp lead over the attention variant was statistically inconclusive.

[Experiment design](results/experiments/README.md#e1-attention-and-direct-projection) · [Scores by seed](results/experiments/scores.csv) · [All contrasts](results/experiments/contrasts.csv) · [WANLI confusion matrices](results/experiments/wanli_confusion.csv)

## Four-role benchmark

Each synthetic context contains four random ten-dimensional vectors. The label is the sign of a weighted sum of aligned and shifted products. Changing the sign of any one vector flips the label. We hold the encoder input fixed and test [all 16 sign patterns](benchmark/README.md#task) for each context.

Hiding one role makes each visible input occur twice with opposite labels, so accuracy is exactly 50%. More generally, no fixed threshold on a sum of functions that each see at most three signs can classify all 16 patterns correctly.

We evaluated the same 78 checkpoints on 256 original contexts and 576 new ones. The last two columns give the mean fraction of contexts in which a run got all 16 answers right. The synthetic task uses a fixed role order and the four-way product directly.

| Model | Original accuracy | New accuracy | Original all 16 | New all 16 |
|---|---:|---:|---:|---:|
| SHOA | 92.14% | 89.63% | 90.30% | 87.70% |
| FixedQuery | 92.14% | 89.63% | 90.30% | 87.70% |
| ShiftProduct | 92.71% | 90.55% | 90.36% | 88.43% |
| Symmetric | 92.24% | 89.65% | 90.49% | 87.53% |
| Factor13 | 65.25% | 70.20% | 57.88% | 63.37% |
| TwoHop | 62.56% | 66.58% | 59.18% | 62.50% |

`TwoHop` compresses a pair of roles before combining it with the remaining two. On new examples, SHOA led it by 23.05 pp in accuracy (simultaneous 95% interval 7.06 to 39.04) and 25.20 pp in complete-context accuracy.

`ShiftProduct` includes the target channel shift and scored 0.93 pp higher than SHOA, a difference the test could not resolve. `FixedQuery` made identical predictions to SHOA. A separate [two-stage classifier](benchmark/README.md#two-stage-classifier) also solves the task by passing pair products between stages.

[New contexts and controls](results/experiments/README.md#four-role-replay) · [Scores by seed](results/experiments/four_role_scores.csv) · [Paired tests](results/experiments/four_role_contrasts.csv)

## Robustness and consistency

SHOA solved all 16 variants in every run for 450 of 576 new contexts, compared with 304 for `TwoHop`. This [count](benchmark/replay_masks.csv) requires 96 correct predictions per context. The significance tests above apply to the six-run means.

| Inputs | Contexts | SHOA accuracy | SHOA, all six runs | TwoHop, all six runs |
|---|---:|---:|---:|---:|
| Original distribution | 192 | 91.58% | 161 | 86 |
| Rescaled channels | 192 | 89.52% | 138 | 115 |
| Noisy inputs, clean labels | 192 | 87.78% | 151 | 103 |
| Pooled | 576 | 89.63% | 450 | 304 |

On the original four-role splits A and B, the accuracy gains over `TwoHop` were 31.66 and 26.29 pp at [message width 8](results/v1.15/w8/comparisons.csv), and 32.09 and 27.00 pp at [width 32](results/v1.15/w32/comparisons.csv). These exploratory comparisons used a separate 24-test correction at each width.

## Minimum message width

A sender sees two roles. A receiver sees the other two and a single message from the sender. For the [exact four-role score](benchmark/RELAY.md#exact-score) with dimension $d$ and circular shift $k$, we derived a lower bound and constructed an encoder that attains it.

| Sender | Minimum number of real values | At $d=10$, $k=1$ |
|---|---:|---:|
| Roles 1 and 2, or 1 and 4 | $2d-\gcd(d,k)$ | 19 |
| Roles 1 and 3 | $d$ | 10 |

The bound assumes continuously differentiable maps, nonzero coordinates on an open product domain and the [verified coefficient ranks](results/experiments/relay_ranks.csv). It applies to exact score recovery. Predicting only the sign is a separate learning problem.

In [34,992 two-stage fits](benchmark/RELAY.md#results-on-new-contexts) at matched message widths, applying `tanh` before multiplication improved accuracy in 2,358 of 2,916 settings. The mean gain was 1.93 pp (95% bootstrap interval 1.81 to 2.06). Applying `tanh` after multiplication gave lower mean log loss, 0.621 versus 0.810.

## Original evaluation

The main experiment compared 13 configurations on 22 splits with six seeds. The `NoPacket` control disables query correction, role messages and auxiliary evidence together. SHOA led it on 19 splits. Twelve gains passed Bonferroni correction for 840 comparisons, including all five new v1.15 splits.

On RAMS, the model classified 2,023 supplied arguments into 65 roles. On MuSiQue-Full, it identified supporting evidence among 72,080 candidate paragraphs. The table shows selected six-run means on a 0 to 100 scale. The last column gives the highest mean among the 12 internal controls.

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

The [gains on RAMS, MuSiQue support and MNLI mismatched](results/README.md#comparison-with-nopacket) held across all six seeds. Differences use unrounded scores.

[Statistical methods](results/README.md) | [All 22 splits](results/v1.15/means.csv) | [Individual runs](results/v1.15/seed_scores.csv) | [Paired comparisons](results/v1.15/comparisons.csv)

## Reproducing the scores

Run these commands from the repository root with Python 3.9 or later.

```bash
python tools/verify_results.py
python benchmark/four_way.py
python benchmark/relay.py
```

The [table checks](tools/verify_results.py) cover 34 result tables and 5,633 comparisons using the standard library. The two benchmarks run on CPU with NumPy. None of these commands downloads weights or examples.

- `four_way.py` regenerates labels and scores the saved predictions for all 832 contexts. Add `--probe` to fit the two-stage classifier. In the [original checkpoint replay](results/experiments/README.md#four-role-replay), all 319,488 predictions matched the archive.
- `relay.py` checks [54 message-width cases](benchmark/RELAY.md#reproduction) and recomputes the paired estimate and confidence interval.

## Installation

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

To run a trained model, follow the [checkpoint guide](CHECKPOINTS.md). The SHOA download contains 60 fits across ten tasks. A separate download holds the 720 matched controls. Both use the same frozen RoBERTa-base files.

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

For text inputs, [build the span features](shoa/features.py) with the original tokenizer. The [loader](shoa/checkpoint.py) restores both fixed projections, the fitted decision rule and the classification threshold.

## Scope and limitations

The 12 internal controls share the adapter’s inputs, training schedules and tensor shapes. The 384-byte figure covers role messages only. We did not measure total training and inference FLOPs or memory traffic at the hardware level.

No split established a statistically significant advantage over every internal control. On the [four additional language panels](results/experiments/README.md#other-classifiers), no accuracy difference between the original adapter and either separately fitted classifier survived correction.

The repository contains aggregate language results and synthetic predictions. The [release archives](CHECKPOINTS.md#downloads) contain the trained adapters. Download [RoBERTa and the original datasets](SOURCES.md) separately. We do not distribute individual language predictions.

## Research history

[v1.15.2](CHANGELOG.md) publishes the original width-16 fits. [v1.15.1](CHANGELOG.md#v1151) adds the attention, role-order, message-width and path-selection studies to the v1.15 adapter. The [revision history](VERSIONS.md) tracks earlier models and their scores on shared test inputs.
