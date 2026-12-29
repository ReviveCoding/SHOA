# Release history

## v1.15.2

The [trained adapters](CHECKPOINTS.md) cover all 780 width-16 fits from v1.15. Each archive contains the original NPZ files and a SHA-256 index. The model, objective and published scores are unchanged.

- [Run sentence inference](shoa/predict.py) with SHOA or any of the 12 matched controls.
- [Rebuild the four span groups](shoa/features.py) and load the stored projections, decision rule and threshold.
- [Replay a checkpoint](benchmark/checkpoint_replay.py) and compare each class decision with the archived four-role predictions.

## v1.15.1

The [follow-up experiments](results/experiments/README.md) cover 576 new four-role contexts and four additional language panels. The release adds the full [relay comparison](benchmark/RELAY.md), with 34,992 fits across 2,916 paired settings. The adapter and original score tables are unchanged.

- `benchmark/four_way.py` now scores the original and additional contexts and checks the paired standard errors.
- `benchmark/relay.py` reproduces the rank and uncertainty calculations. Use `--fit 1136` to train the two networks at dimension 10 and width 19.
- `tools/verify_results.py` checks 34 tables and 5,633 comparisons.
- The [FP32 regression test](MODEL.md#numerical-checks) accounts for rounding across batch positions while retaining the exact check for changes to disabled inputs.

## v1.15.0

The first public release includes the PyTorch adapter for frozen RoBERTa-base, the selection rule, CPU tests and results from research revisions v1.13 through v1.15.

The four-role benchmark contains 256 held-out contexts with 16 variants each. SHOA averaged 92.14% accuracy across six seeds and classified every variant correctly in 90.30% of contexts. The product baseline scored 65.25% with corresponding channels and 92.71% with one-channel shifts.

On RAMS role classification, SHOA gained 20.22 macro F1 points over the model with the relation pathway disabled. The corresponding gain on MNLI mismatched was 13.37 accuracy points. Both differences passed the adjusted paired test. No evaluation split showed a significant advantage over all 12 controls.

### Checking the original results

```bash
python tools/verify_results.py
python benchmark/four_way.py
```

The first command checks 1,717 comparisons using the Python standard library. The second uses NumPy to score the saved synthetic predictions. The archive excludes pretrained weights, trained checkpoints, original text data and individual language predictions.

[Adapter](https://github.com/ReviveCoding/SHOA/blob/main/MODEL.md) | [Benchmark](https://github.com/ReviveCoding/SHOA/tree/main/benchmark) | [Results](https://github.com/ReviveCoding/SHOA/tree/main/results)
