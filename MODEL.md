# SHOA adapter

The [encoder](shoa/backbone.py) caches the CLS attention row from the last two blocks of RoBERTa-base. The [adapter](shoa/model.py) uses the penultimate block to form a query and the final block to apply the role updates. In the state dictionary, these blocks are `encoder.layer.10` and `encoder.layer.11`, respectively.

All 12 encoder blocks stay frozen. At width 16 the adapter has 167,154 trainable parameters plus 97 per output class. The count includes modules shared across configurations. The two fixed projections are buffers.

## Grouped attention

Each valid token belongs to the background group or to one of four marked spans. For a single head, let $s_i$ and $v_i$ denote the attention score and value of token $i$. The encoder stores the log mass and weighted mean value for each group $G_g$.

```math
L_g = \log\sum_{i\in G_g}\exp(s_i),
\qquad
\bar v_g = \sum_{i\in G_g} \exp(s_i-L_g) v_i.
```

Suppose a relation adds a score offset $\delta_g$ and a value offset $\Delta v_g$ to every token in group $g$. The resulting attention output is

```math
o = \sum_{g=0}^{4} \operatorname{softmax}(L+\delta)_g
    (\bar v_g + \Delta v_g).
```

A common score offset cancels in the ratio of any two token weights within a group. The adapter can therefore redistribute attention across spans while preserving the relative weights inside each span. The [unit test](tests/test_model.py) compares the grouped calculation with token-level attention under the same score offsets.

## Forward pass

The adapter first reweights the cached groups in the penultimate block. It subtracts the original attention output and projects the difference into the query. This step uses the cached values without rerunning the block.

For each candidate ordering of the roles, the adapter constructs a pairwise term and extends it to three and four roles. The three paths share weights. The first uses the pairwise term, the second mixes interaction orders, and the third adds a nonlinear residual to the second.

Each path produces four messages. A message shifts the attention score of its span separately for each head and adds a value vector shared across heads. Both offsets are zero for the background. The classifier receives the frozen block output and a direct projection of the mean role message.

On the [synthetic benchmark](benchmark/README.md), the role order is fixed and the middle path uses the four-way product directly. The residual includes another factorization of that product and a learned term. Replacing the learned query with a fixed query left every final prediction unchanged on these two splits.

## Inputs

Use a RoBERTa-base state dictionary with or without the `roberta.` prefix. Keep all tensors on the same device. The experiments used FP16 for frozen weights and FP32 for trainable parameters.

| Argument | Shape | Meaning |
|---|---|---|
| `ids` | B × T | Token IDs with start token 0 and pad token 1 |
| `segment` | B × T | Background 0 and four nonempty role groups 1 through 4 |
| `role` | B × 4 × 16 | Per-role features including a four-way position indicator |
| `observations` | B × 4 × 16 | Observable overlap, order and polarity cues |
| `prior` | 16 × 8 | Fixed projection of each role's features |
| `old` | 24 × 8 | Fixed projection after feature expansion |

For the language experiments, we appended four spans of up to eight subword tokens each to the text pair. The total sequence length was 112. Group 0 contained the original pair and separators. Natural language inference (NLI) used windows around candidate predicates. For synthetic events, the grammar determined how to extract and normalize spans.

[Feature extraction](shoa/features.py) reproduces the v1.15 token layout and span descriptors. The [checkpoint loader](CHECKPOINTS.md) restores the original `prior` and `old` matrices. Training with replacement features or projections changes the experiment.

## Training

Build the adapter once and retain the optimizer across batches. The example below takes one weighted gradient step.

```python
import torch
from shoa import Adapter
from shoa.backbone import encode

def build(weights, prior, old, device):
    model = Adapter(weights, C=3, prior=prior, old=old, task="nli")
    return model.to(device)

def step(model, optimizer, weights, ids, segment, role, observations, labels, sample_weights):
    x = encode(weights, ids, segment, role, observations)
    optimizer.zero_grad(set_to_none=True)
    loss = model.objective(x, labels, sample_weights)
    loss.backward()
    optimizer.step()
    return loss.detach()
```

`encode` returns a tuple in the order expected by `Adapter.forward`.

| Index | Tensor | Shape |
|---:|---|---|
| 0 | CLS input to the final block | B × 768 |
| 1 | Mean hidden state of each span | B × 4 × 768 |
| 2, 6 | Log masses in the final and penultimate blocks | B × 12 × 5 |
| 3, 7 | Group values in the final and penultimate blocks | B × 12 × 5 × 64 |
| 4, 5 | Role features and observations | B × 4 × 16 |

## Prediction and selection

For each higher-order path, the training loss distinguishes corrections from regressions relative to the pairwise prediction. A correction changes a wrong answer to a right one. A regression does the reverse. The loss gives positive targets triple weight. The four output scores are uncalibrated.

Across the [six NLI splits](results/v1.15/components.csv), the residual increased the number of correct predictions from 135,708 to 136,464. After selection, 135,735 predictions were correct. Selection reduced the net gain from 756 to 27. The 242,748 predictions include repeated examples across seeds. The [selection experiment](results/experiments/README.md#e4-path-selection) traces these changes and compares 13 rules on the same logits.

`model.outputs(x)` returns the logits from all three paths, the four scores, an evidence logit and the number of retained candidates. For a new fit, estimate the [selection rule](shoa/policy.py) on development data only. For a released checkpoint, `fit.predict(inputs)` applies its saved rule and threshold.

```python
from shoa import policy

# dev and test are packed NumPy arrays from model.outputs(...).detach().cpu().numpy()
def predict(dev, dev_labels, dev_domains, test, classes=3):
    rule, _ = policy.estimate(dev, dev_labels, dev_domains, classes)
    logits, utility = policy.unpack(test, classes)
    fused, weights = policy.route(logits, utility, rule)
    return policy.classify(fused), weights
```

For binary F1 tasks, call `policy.cut` on the combined development logits and pass the resulting threshold to `policy.classify`. The selection rule can assign all the weight to one path for an entire run.

## Experimental settings

The main experiment used width 16, batch size 512 and a learning rate of 0.002. Ten training runs for each of 13 configurations and six seeds yielded 780 fits. The width 8 and 32 experiments added 60 fits. MNLI and ANLI shared one fit per configuration and seed. The synthetic and language tasks used separately trained models.

At width 16, the FP16 role messages occupy 384 bytes per example across all three paths (3 × 4 × 16 × 2). The two-stage control also passes a 64-byte intermediate. Both methods can reread shared context tensors, so these counts cover only the messages. Candidate selection retained one ordering on the synthetic four-role splits and both candidates on every other split. The [role-order experiment](results/experiments/README.md#e2-role-order) measures how often the two orders tie and what happens when the ranking function can distinguish them.

## Numerical checks

With `NoPacket`, the three paths send identical vectors to the classifier in the CPU test fixture. On PyTorch 2.15.0 with AVX2, applying the same 96-to-3 linear layer to nine copies of one vector produced a maximum difference of `5.96e-8` between the ninth row and the first eight. Repeating the call with the same layout reproduced the same values.

The old test used only a relative tolerance. For a logit near 0.044, it allowed about `4.4e-9`, less than the observed difference of `2.98e-8`. The [regression tests](tests/test_model.py) keep the relative tolerance of `1e-7` and add an absolute allowance of eight FP32 machine epsilons (about `9.54e-7`) for the unit-scale logits in this fixture. This allowance applies only to comparisons across path positions. The model, training objective and evaluation metrics use their original arithmetic.

## Related work

[Clift et al. (2019)](https://arxiv.org/abs/1909.00668) use tensor products of values in higher-order attention. [Li and Liang (2021)](https://aclanthology.org/2021.acl-long.353/) learn continuous prefixes for a frozen language model. SHOA conditions the update on four spans from the current input and applies it to the scores and values in the final CLS attention row.

The four-role benchmark is related to the contrast sets of [Gardner et al. (2020)](https://aclanthology.org/2020.findings-emnlp.117/). The synthetic task enumerates all 16 sign patterns for each context, so a single inconsistent prediction lowers the exact-context score.
