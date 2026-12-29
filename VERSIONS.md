# Research history

[v1.15.2](CHECKPOINTS.md) makes the width-16 checkpoints available for inference. [v1.15.1](CHANGELOG.md#v1151) publishes the follow-up experiments on the v1.15 adapter. The model and training objective are unchanged from [v1.15.0](https://github.com/ReviveCoding/SHOA/releases/tag/v1.15.0). Earlier version numbers identify research revisions.

| Revision | Experiment | Records |
|---|---|---|
| v1.6 | Trained the syntax model later used in v1.8 | Historical reference |
| v1.8 | Retained the trained syntax path | Historical reference |
| v1.12 | Combined repeated observations before assigning roles, using v1.11 weights | Historical reference |
| v1.13 | Evaluated eight configurations on 12 splits | [Means](results/v1.13/means.csv) and [comparisons](results/v1.13/comparisons.csv) |
| v1.14 | Compared channel alignment and two-stage computation | [Means](results/v1.14/means.csv) and [comparisons](results/v1.14/comparisons.csv) |
| v1.15 | Evaluated three prediction paths using the last two attention blocks | [Code](shoa/), [tests](tests/), [benchmark](benchmark/) and [results](results/v1.15/) |

On the G/H grammar inputs, the v1.8 syntax model reproduced 96.24% accuracy across 12 seeds. The v1.15 model trained for natural language inference scored 49.95% when applied directly to the same grammar task. The two scores come from different training protocols.

## SHOA scores by revision

These seven evaluations used the same test inputs. Each column gives the mean for that revision on a 0 to 100 scale. Training protocols and seeds varied across revisions.

| Evaluation | Metric | v1.13 | v1.14 | v1.15 |
|---|---|---:|---:|---:|
| MNLI | Accuracy | 60.18 | 62.47 | 62.72 |
| ANLI | Accuracy | 36.71 | 34.90 | 34.17 |
| RAMS | Macro F1 | 32.95 | 27.31 | 31.28 |
| SciREX | Positive F1 | 62.06 | 59.93 | 60.69 |
| ContractNLI | Macro F1 | 60.92 | 58.80 | 60.35 |
| MuSiQue answerability | Accuracy | 56.28 | 58.42 | 58.50 |
| MuSiQue support | Positive F1 | 38.64 | 41.08 | 41.57 |

The four-role benchmark used fresh contexts in v1.15. For that task, compare each model with the controls from the same revision.
