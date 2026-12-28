# Inside the SHOA adapter

The design links three decisions. It selects a role ordering, uses those roles to change what CLS reads and estimates when an alternative prediction is worth using.

SHOA keeps all 12 layers of RoBERTa-base frozen. At width 16, the [adapter](shoa/model.py) registers 167,154 trainable parameters before the output classifier. Each class adds 96 weights and one bias, giving 167,445 parameters for three-way natural-language inference. This count includes modules shared across the experimental configurations. It excludes the backbone and two fixed role projections.

## How a role changes attention

The [encoder](shoa/backbone.py) records the CLS attention row in layers 11 and 12. It partitions valid tokens into background and four marked groups. For one head, let $s_i$ and $v_i$ be the score and value of token $i$. Each group $G_g$ needs only two cached quantities.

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

The score offset cancels when normalizing inside a group. If a role’s total attention rises from 10% to 20%, two tokens that split its weight 3 to 1 still split it 3 to 1. The grouped calculation gives the same result as applying these offsets token by token, up to floating-point rounding. The [grouping test](tests/test_model.py) checks the score identity against full token attention.

| Stage | Operation | Effect |
|---|---|---|
| Layer 11 | Reweight the cached groups and subtract the original attended value | The difference steers the adapter query without rerunning the layer |
| Role interaction | Combine ordered pairs, triples and four-role products, then form a separate nonlinear residual | Produce three candidate predictions from shared parameters |
| Layer 12 | Apply head-specific score offsets and value changes shared across heads, leaving the background offsets at zero | Change both how much CLS reads from a role and what that role contributes |
| Classifier | Combine the frozen block output with a direct projection of the role messages | Retain a direct route from the interaction to the prediction |

The synthetic four-role task uses a fixed role order and an explicit four-way product in the middle path. Its final decisions match the fixed-query control. Those scores therefore tell us about composition under the supplied alignment choices. They provide no evidence that learned query selection helped on that task.

## Relation to earlier work

| Research direction | Earlier work | What SHOA tests |
|---|---|---|
| Higher-order attention | [Clift et al. (2019)](https://arxiv.org/abs/1909.00668) combine value vectors through tensor products in a simplicial Transformer. | Can four marked roles steer an existing CLS attention row through group-level score and value changes? |
| Frozen-model adaptation | [Li and Liang (2021)](https://aclanthology.org/2021.acl-long.353/) learn continuous prefixes for generation with frozen model parameters. | Can the roles in each example supply the intervention, with separate predictions for different interaction orders? |
| Contrast sets | [Gardner et al. (2020)](https://aclanthology.org/2020.findings-emnlp.117/) evaluate changes in predictions under meaningful input perturbations. | Does a model get every one of the 16 controlled variants right, and does it still do so across training seeds? |

These papers give architectural and evaluation context. The [experiment tables](results/README.md) compare the implementations in this repository.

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

The input order for a cached batch is CLS, four pooled roles, final log masses, final values, role features, observations, penultimate log masses and penultimate values. The two log-mass arrays have shape B × 12 × 5. The two value arrays have shape B × 12 × 5 × 64. Both layers use the [grouped calculation above](#how-a-role-changes-attention).

## Paths and selection

The classifier produces low-order, base higher-order and residual higher-order logits. For each richer path, training distinguishes two events relative to the low-order prediction. A correction turns an error into a correct answer. A regression turns a correct answer into an error. Predicting these outcomes separately gives four utility scores.

This distinction matters in the [six NLI panels](results/v1.15/components.csv). Across 242,748 decisions including repeats across seeds, the residual path gained 756 net correct answers over the base higher-order path. The selection policy gave back 729, leaving a net gain of 27. Both comparisons use shared weights.

`model.outputs(x)` packs those logits, four utility scores, an evidence logit and the number of surviving candidates. Fit the mixing rule on development data only.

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
- The three paths emit four role messages each. At width 16, their FP16 payload is 3 × 4 × 16 × 2 = 384 bytes per example. The two-stage comparison also uses a 64-byte intermediate. Operators share the same graph and can read common context tensors again. These byte counts describe named tensors only.
- A role reversal can leave candidate scores tied. On the two cross panels the order was fixed and one candidate was retained. On the remaining panels both slots were retained. The tested configuration did not demonstrate input-adaptive savings.
- A channelwise product of four inputs can be reassociated. The additional cross residual includes a repeated product and a learned nonlinear term. The observed results do not establish an irreducible advantage over two-stage computation.
