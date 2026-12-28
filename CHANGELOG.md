# SHOA v1.15.0

The first public release includes the PyTorch adapter for frozen RoBERTa-base, the selection rule, CPU tests and results from research revisions v1.13 through v1.15.

The four-role benchmark contains 256 held-out contexts with 16 variants each. SHOA averaged 92.14% accuracy across six seeds and classified every variant correctly in 90.30% of contexts. The product baseline scored 65.25% with corresponding channels and 92.71% with one-channel shifts.

On RAMS role classification, SHOA gained 20.22 macro F1 points over the model with the relation pathway disabled. The corresponding gain on MNLI mismatched was 13.37 accuracy points. Both differences passed the adjusted paired test. No evaluation split showed a significant advantage over all 12 controls.

## Checking the results

```bash
python tools/verify_results.py
python benchmark/four_way.py
```

The first command checks 1,717 comparisons using the Python standard library. The second uses NumPy to score the saved synthetic predictions. The archive excludes pretrained weights, trained checkpoints, original text data and individual language predictions.

[Adapter](https://github.com/ReviveCoding/SHOA/blob/main/MODEL.md) | [Benchmark](https://github.com/ReviveCoding/SHOA/tree/main/benchmark) | [Results](https://github.com/ReviveCoding/SHOA/tree/main/results)
