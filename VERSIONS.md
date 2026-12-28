# Research milestones

The GitHub tag v1.15.0 packages research revision v1.15. Earlier numbers below identify experimental milestones. They are not separate GitHub tags. The source here implements v1.15. The CSVs preserve comparisons from the last three revisions.

| Revision | Reason to keep it | Available in this release |
|---|---|---|
| v1.6 | Weight lineage for the earlier syntax path | Historical note |
| v1.8 | Reference for preserving the learned syntax path | Historical note |
| v1.12 | Controlled study of combining repeated observations before role binding | Historical note |
| v1.13 | Early public benchmark reference with strong task-specific results | [Means](results/v1.13/means.csv) and [comparisons](results/v1.13/comparisons.csv) |
| v1.14 | Alignment and two-stage comparison reference | [Means](results/v1.14/means.csv) and [comparisons](results/v1.14/comparisons.csv) |
| v1.15 | Two attention sites, three prediction paths and held-out evaluation | [Implementation](shoa/), [tests](tests/), [synthetic evaluation](benchmark/) and [results](results/v1.15/) |

The retained v1.8 path reproduced 96.24% on the earlier G/H grammar inputs across 12 seeds. The v1.15 NLI path scored 49.95% on direct G/H transfer. The archived reference score belongs to v1.8. The v1.12 study used v1.11 weights and examined repeated observations in a separate protocol.

## Selected historical means

Scores are in points on a 0–100 scale. The table uses the SHOA configuration of each revision. Training protocols and seeds differ. Each column represents its own experiment.

| Evaluation | Metric | v1.13 | v1.14 | v1.15 |
|---|---|---:|---:|---:|
| MNLI | Accuracy | 60.18 | 62.47 | 62.72 |
| ANLI | Accuracy | 36.71 | 34.90 | 34.17 |
| RAMS | Macro F1 | 32.95 | 27.31 | 31.28 |
| SciREX | Positive F1 | 62.06 | 59.93 | 60.69 |
| ContractNLI | Macro F1 | 60.92 | 58.80 | 60.35 |
| MuSiQue answerability | Accuracy | 56.28 | 58.42 | 58.50 |
| MuSiQue support | Positive F1 | 38.64 | 41.08 | 41.57 |

The same evaluation inputs were used for these seven panels. Agreement across versions measures repeatability on those inputs. The cross panels used new draws in v1.15 and should be compared against controls within each revision.
