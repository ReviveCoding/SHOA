## SHOA v1.15.0

This first public release introduces a PyTorch adapter that lets four marked roles jointly steer attention in frozen RoBERTa-base. The adapter changes both CLS attention scores and values. Three prediction paths expose which decisions higher-order interactions correct, which they damage and which gains survive the final selection policy.

### Findings

- SHOA reached 92.14% accuracy on 4,096 held-out synthetic examples. It solved 90.30% of complete contexts, each requiring 16 correct answers. For 205 of 256 contexts, every seed got all 16 answers right.
- Providing the product control with candidate channel shifts raised its mean accuracy from 65.25% to 92.71%. The benchmark makes the contribution of alignment directly measurable.
- SHOA beat the relation-disabled control on 12 of 22 panels after adjustment for 840 comparisons, including all five new panels. Gains included 20.22 macro F1 points on RAMS role classification and 13.37 accuracy points on MNLI mismatched.

The relation-disabled control removes several interventions together. No prespecified panel established a win over every control. Hardware-level equality of FLOPs and memory traffic remains unverified.

### Reproduce the reported scores

Run `python tools/verify_results.py` to check 1,717 statistical comparisons across v1.13 through v1.15. With NumPy, run `python benchmark/four_way.py` to regenerate synthetic targets and score the released decisions for all 13 configurations and six seeds. Both checks run on CPU.

The bundle includes the adapter, frozen encoder feature extraction, selection policy, tests, synthetic decisions and aggregate results. Training requires external weights, datasets, descriptors and projections. The archive excludes trained checkpoints, original text examples, per-item language predictions and machine-specific scripts.

[Quick start](https://github.com/ReviveCoding/SHOA#verify-the-results-on-cpu) · [Adapter design](https://github.com/ReviveCoding/SHOA/blob/main/MODEL.md) · [Benchmark](https://github.com/ReviveCoding/SHOA/tree/main/benchmark) · [Results and statistical methods](https://github.com/ReviveCoding/SHOA/tree/main/results)
