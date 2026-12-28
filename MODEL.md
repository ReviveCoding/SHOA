# Adapter guide

SHOA v1.15 uses a frozen 12-layer RoBERTa-base encoder and learns an adapter. The [encoder](shoa/backbone.py) records grouped CLS attention at the last two layers. The [adapter](shoa/model.py) uses a change in the penultimate layer's attended value to form its query. At the final layer it changes both the attention scores and the values. A direct projection from the relation features also reaches the classifier. There is no full rerun of the penultimate layer after the query correction.

## Input contract

Use the state dictionary of the original RoBERTa-base architecture. The public interface accepts keys with or without the `roberta.` prefix. Supply the tensors on the same device. Weights for the encoder are external. The study used half-precision frozen tensors and full-precision trainable parameters. CPU tests also cover a random frozen block.

| Argument | Shape | Meaning |
|---|---|---|
| `ids` | B × T | Token IDs with start token 0 and pad token 1 |
| `segment` | B × T | Background 0 and four nonempty role groups 1–4 |
| `role` | B × 4 × 16 | Per-role features including a four-way position indicator |
| `observations` | B × 4 × 16 | Observable overlap, order and polarity cues |
| `prior` | 16 × 8 | Fixed projection of each role's features |
| `old` | 24 × 8 | Fixed projection after feature expansion |

The original language runs appended four role spans to the text pair, using at most eight subword tokens per span and a total length of 112. Group 0 contained the text pair and separators. Natural-language inference used windows around candidate predicates. Synthetic event inputs used the known grammar to extract and normalize spans. The task-specific rules that produce these descriptors and the two historical projection matrices are external inputs to this release. Substituting new descriptors or projections defines a new experiment.

## Wiring a model

This function accepts tensors from the caller. It demonstrates one weighted training step on cached features. In a training loop, create the adapter once, keep the optimizer across batches and use the same role definitions on the development split.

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

The input order for a cached batch is CLS, four pooled roles, final log masses, final values, role features, observations, penultimate log masses and penultimate values. The two log-mass arrays have shape B × 12 × 5. The two value arrays have shape B × 12 × 5 × 64. For each group, the log mass is the log-sum-exp of the token scores and the value is the corresponding within-group softmax mean. This preserves the effect of a constant logit offset per group, up to numerical precision.

## Paths and selection

The classifier computes low-order, base higher-order and residual higher-order logits. `model.outputs(x)` packs those logits, four utility scores, an evidence logit and the number of surviving candidates. Fit the mixing rule on development data only.

```python
from shoa import policy

# dev and test are packed NumPy arrays from model.outputs(...).detach().cpu().numpy()
def predict(dev, dev_labels, dev_domains, test, classes=3):
    rule, _ = policy.estimate(dev, dev_labels, dev_domains, classes)
    logits, utility = policy.unpack(test, classes)
    fused, weights = policy.route(logits, utility, rule)
    return policy.classify(fused), weights
```

For binary F1 tasks, estimate the cut with `policy.cut` on fused development logits and pass it to `policy.classify`. Utility scores use an asymmetric training loss and are uncalibrated. The routing policy may select a single fixed branch for an entire fit.

## Experimental conditions and limitations

- The main run used six seeds, batch size 512, learning rate 0.002 and width 16. Ten task-specific training runs per seed and configuration gave 780 fits. The two exploratory width studies added 60 fits. MNLI and ANLI shared one training run per seed and configuration. Independent training of synthetic and language tasks limits conclusions about transfer between them.
- The three outgoing tensors together use 384 bytes per example at width 16 in FP16. The two-stage comparison also uses a 64-byte intermediate. Operators share the same graph and can read common context tensors again. These byte counts describe named tensors only.
- A role reversal can leave candidate scores tied. On the two cross panels the order was fixed and one candidate was retained. On the remaining panels both slots were retained. The tested configuration did not demonstrate input-adaptive savings.
- A channelwise product of four inputs can be reassociated. The additional cross residual includes a repeated product and a learned nonlinear term. The observed results do not establish an irreducible advantage over two-stage computation.
- On the six natural-language inference panels, the residual path added 756 correct decisions over the base higher-order path. The selection policy then lost 729 net correct decisions. The 242,748 recorded decisions include repeated seeds. These path comparisons use shared weights.
