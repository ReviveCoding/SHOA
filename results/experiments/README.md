# What changes the prediction?

We used the v1.15 adapter to test three parts of its forward pass. E1 varies how a role message reaches the classifier. E2 changes how the adapter ranks two orderings of the same roles. E4 keeps the logits fixed and changes the rule that selects a prediction. [E3](../../benchmark/RELAY.md) studies the width of a message between two small networks.

The [original evaluation](../README.md) covered 22 splits. We fixed the primary comparisons locally before scoring the four new panels. The original results were already known. We used the same six training seeds throughout.

| New panel | Examples | Groups | Final SHOA accuracy | Purpose |
|---|---:|---:|---:|---|
| [WANLI](https://huggingface.co/datasets/alisawuffles/WANLI/blob/61c95318fd71/test.jsonl), filtered | 4,830 | 4,825 | 44.14% | Primary language test |
| Role, voice and negation | 3,072 | 256 | 34.59% | Controlled changes to event arguments |
| [HANS](https://github.com/tommccoy1/hans) | 30,000 | 30 | 53.84% | Entailment versus other, grouped by subcase |
| [ROLE-1500](https://github.com/text-machine-lab/extending_psycholinguistic_dataset) derivative | 1,756 | 439 | 50.00% | Binary inference from paired clauses |

The screen excluded pairs if either normalized sentence appeared in the checked earlier material. It retained 4,830 of 5,000 WANLI pairs. Shared paraphrases or pretraining examples can remain. HANS informed earlier work. The ROLE-1500 derivative uses mechanical labels for direct and reversed arguments and measures a different task from the original cloze test.

## E1. Attention and direct projection

We switched four connections on and off. The digits in a run name indicate, in order, the penultimate query correction (Q), final attention score offset (S), value update (V) and direct projection into the classifier (D). We disabled the separate evidence signal for this comparison.

`F` holds the trained parameters fixed. `T` fits each of the 16 combinations from scratch. `Ref` is the original adapter. `H` is the residual path before selection, and `pred` is the final prediction. All four primary E1 and E2 comparisons used `H`.

| Panel | Comparison | Accuracy change, points | Simultaneous 95% interval | Adjusted p |
|---|---|---:|---:|---:|
| WANLI | Fixed weights, `F1110` vs `F0000` | +7.75 | [-5.25, 20.75] | 0.290 |
| WANLI | Retrained, `T1110` vs `T0000` | +5.67 | [1.27, 10.07] | 0.0177 |
| WANLI | Directional ranking, `E11` vs `E01` | +0.60 | [-1.48, 2.68] | 1.000 |
| Role, voice and negation | Directional ranking, `E11` vs `E01` | -0.01 | [-1.15, 1.13] | 1.000 |

On WANLI, retraining with attention raised accuracy from 37.81% to 43.48%. All six seeds improved. Across 28,980 decisions, 6,032 errors became correct and 4,388 correct answers became errors. The [confusion matrices](wanli_confusion.csv) show where the net gain came from.

| True label | Correct without updates | Correct with attention | Change |
|---|---:|---:|---:|
| Entailment | 4,091 | 7,866 | +3,775 |
| Neutral | 4,319 | 2,594 | -1,725 |
| Contradiction | 2,546 | 2,140 | -406 |

Two comparisons limit the interpretation. The direct projection alone (`T0001`) reached 44.00%, 0.52 points above `T1110` (adjusted $p=1$). Always predicting the most frequent label, neutral, would score 47.66% on this sample. The latter uses test label frequencies and serves only as a reference.

[Scores by seed](scores.csv) · [All contrasts](contrasts.csv) · [Subgroup counts](diagnostics.csv)

## E2. Role order

The original ranking function gives an ordered pair and its reversal the same score. With equal weights, the antisymmetric part cancels when the two messages are averaged. E2 adds a directional term to the ranking function. The first digit controls this term and the second controls whether the interaction preserves order.

In a [replay of six historical inference splits](ranking.csv), the original rule tied exactly on all 242,748 decisions. The directional rule had no exact ties and one gap below $10^{-6}$. Removing ties did little for accuracy on either new primary comparison. On the generated panel, the original model got none of the 1,024 reversed arguments right in any seed. These reversals all carry the neutral label, which confounds role order with label preference.

## Four-role replay

In this exploratory test we checked the 78 original checkpoints against the [archived benchmark](../../benchmark/README.md) before evaluating new contexts. All 319,488 original predictions matched. Only the four role fields vary in this task. The encoder input stays fixed. Each new context has 16 sign patterns, for a total of 9,216 examples.

| New contexts | Count | Accuracy | All 16 correct |
|---|---:|---:|---:|
| Same distribution | 192 | 91.58% | 90.10% |
| Shifted channel scales | 192 | 89.52% | 87.33% |
| Noisy inputs, clean labels | 192 | 87.78% | 85.68% |
| Pooled | 576 | 89.63% | 87.70% |

SHOA scored 23.05 points above `TwoHop` on pooled accuracy (simultaneous 95% interval 7.06 to 39.04, adjusted $p=0.0087$). It trailed `ShiftProduct` by 0.93 points (interval -3.67 to 1.81). `FixedQuery` gave identical predictions. Hiding the fourth role or disabling all role updates yielded 50% accuracy.

The [96 comparisons](four_role_contrasts.csv) cover 12 controls, two metrics and four panels including the pooled result. Nine controls scored significantly below SHOA on pooled accuracy after Bonferroni adjustment. The table also reports Holm-adjusted values. The [seed scores](four_role_scores.csv) and [control checks](four_role_checks.csv) summarize the new examples. The [synthetic prediction masks](../../benchmark/replay_masks.csv) let the scoring script reconstruct these results. The 576 contexts also appear in the initial E3 study at dimension 10 and unit shift. The full E3 extension uses fresh test contexts.

## E3. Two-stage computation

The [relay study](../../benchmark/RELAY.md) gives the minimum message width for exact recovery of the real-valued score on a nonzero domain. It also tests how well two networks learn the binary label. One applies the nonlinearity before multiplying the pair projections. The other applies it to the product.

At the theoretical width with a unit shift, known alignment, clean training and FP32 messages, the early and late networks scored 70.35% and 67.44% on the original shifted inputs. On fresh shifted inputs they scored 70.65% and 67.86%. Across the [full grid](relay_cells.csv), early gained 1.93 points on average. Late assigned better probabilities by both log loss and Brier score. The width calculation bounds exact score recovery only.

## E4. Path selection

The classifier evaluates three paths with shared weights. `L` uses the pairwise interaction, `H0` adds higher orders and `H` adds the residual. The original selector mixes their logits. The six historical language splits give the following [paired counts](paths.csv), including all six seeds.

| Step | Correct | Errors fixed | Correct answers lost | Net change |
|---|---:|---:|---:|---:|
| Higher orders (`H0`) | 135,708 | | | |
| Residual (`H`) | 136,464 | 7,879 | 7,123 | +756 |
| Original selector | 135,735 | 5,357 | 6,086 | -729 |

Of the 107,013 remaining errors, 95,173 could not be corrected by any convex combination of the three path logits. The [upper bound](selection_bounds.csv) allows a separate choice for each example with knowledge of its label. It puts the ceiling at 147,575 correct decisions out of 242,748 (60.79%) for these fixed logits.

We compared [13 rules](policy_scores.csv) with the same logits, fitting on grouped MNLI and ANLI development data. The two primary tests compared `direct_gain_H` on WANLI with `H` and the original selector. It fixed 198 and lost 186 relative to `H`, a gain of 0.04 points. Relative to the original selector it fixed 471 and lost 480, a loss of 0.03 points. Both [adjusted p-values](policy_contrasts.csv) were 1.

## Other classifiers

The 12 controls share the adapter architecture. On the four new language panels, none of the 288 comparisons of `Ref`, `T1110` and `E11` against these controls cleared the exploratory threshold. In [contrasts.csv](contrasts.csv) these rows have a `right` field starting with `B_`.

The [two additional classifiers](classifiers.csv) use a linear head on frozen RoBERTa features and XGBoost on observed features. SHOA scored significantly higher than each on MNLI, SNLI, English XNLI and held-out SNLI. No difference on the four new panels survived adjustment. The 36 comparisons condition on one fit per additional classifier. Feature access and training costs differ.

[Class recall](class_recall.csv) uses 0 for entailment, 1 for neutral and 2 for contradiction on three-class tasks. On binary tasks 1 means non-entailment. The [shared error counts](classifier_overlap.csv) distinguish individual examples from decisions repeated across seeds.

## Reading the tables

The 2,292 sets of predictions for E1 and E2 include 960 E1 refits and 240 E2 refits. The rest use existing parameters. A fitted model can cover several test splits. Scores in `scores.csv` are fractions. Differences in `contrasts.csv` are points, with positive values favoring the left model. Rows with blank model names are factorial contrasts averaged over the other switches. The [original metrics](../README.md#evaluation-splits) apply to the historical splits.

We combined paired seed variance with a leave-one-group-out jackknife and used two-sided t intervals with five degrees of freedom. The estimate can count some interaction variance twice. Bonferroni multipliers were 4 for the primary E1 and E2 tests and 2 for E4. The other comparisons used 3,616 and 168, respectively. The exact seed sign flips in the tables provide a sensitivity check. The relay study uses its own paired bootstrap and sign-flip analysis.

Run `python tools/verify_results.py` at the repository root. The script checks hashes, derives pairwise and factorial differences from seed scores, verifies the recorded intervals against their standard errors and checks the decision counts. Recomputing the language-task group standard errors or the convex upper bound would require individual predictions or logits. The release contains aggregate language results only. No hardware counters were collected for total training and inference FLOPs or memory traffic.
