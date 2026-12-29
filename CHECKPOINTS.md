# Trained SHOA adapters

Use the SHOA archive to classify a sentence pair or rerun a synthetic experiment. Download the controls archive to change the interaction operator while keeping the task and seed fixed. Both archives contain the original v1.15 fits at width 16.

## Downloads

| Archive | Contents | Size |
|---|---|---:|
| [SHOA-v1.15.2-shoa.zip](https://github.com/ReviveCoding/SHOA/releases/download/v1.15.2/SHOA-v1.15.2-shoa.zip) | SHOA, 10 tasks, 6 seeds | 36.1 MiB |
| [SHOA-v1.15.2-controls.zip](https://github.com/ReviveCoding/SHOA/releases/download/v1.15.2/SHOA-v1.15.2-controls.zip) | 12 matched operators, 10 tasks, 6 seeds | 433.3 MiB |

Keep the ZIPs intact. Each contains a SHA-256 index and [source notes](SOURCES.md). The [loader](shoa/checkpoint.py) checks the index and the selected file before it reads any arrays. It disables pickle loading. To check every file, run `python -m shoa.checkpoint` with one or both ZIP paths.

The controls are `Factor13`, `Cross14`, `ShiftProduct`, `TwoHop`, `TwoHopShift`, `SelfAttention`, `DotPair`, `PairMLP`, `Symmetric`, `FixedQuery`, `Cubic` and `NoPacket`. These are operators in the same adapter. The separate linear probe and XGBoost comparisons and the width-8 and width-32 studies fall outside this set.

## Classify a sentence pair

From the repository root, install the inference dependencies. Place the SHOA ZIP in the same directory. Download the official [model.safetensors](https://huggingface.co/FacebookAI/roberta-base/resolve/e2da8e2f811d1448a5b465c236feacd80ffbac7b/model.safetensors) and [tokenizer.json](https://huggingface.co/FacebookAI/roberta-base/resolve/e2da8e2f811d1448a5b465c236feacd80ffbac7b/tokenizer.json) into a directory named `roberta-base`. We verified the [encoder snapshot](https://huggingface.co/FacebookAI/roberta-base/tree/e2da8e2f811d1448a5b465c236feacd80ffbac7b) against the training files. The loader checks both SHA-256 values before inference. It does not contact a model hub.

```bash
python -m pip install -e ".[inference]"
python -m shoa.checkpoint SHOA-v1.15.2-shoa.zip
python -m shoa.predict SHOA-v1.15.2-shoa.zip roberta-base "A child is reading a book." "A child is reading."
```

The default fit uses seed 15013 and runs on CPU. It predicts `entailment` for this example. The output includes three unnormalized class scores and the weights assigned to the pairwise, mixed and residual paths. Pass `--device cuda` to run on a compatible GPU.

To compare against a two-stage model, keep the input and seed fixed.

```bash
python -m shoa.predict SHOA-v1.15.2-controls.zip roberta-base "A child is reading a book." "A child is reading." --arm TwoHopShift --seed 15013
```

## Python interface

Encode a batch once and reuse it across compatible fits. The encoder and adapter must use the same frozen weights on the same device.

```python
from shoa.backbone import encode
from shoa.checkpoint import backbone, load_checkpoint
from shoa.features import NLI, batch, sentence_pair

weights, tokenizer = backbone("roberta-base")
examples = [sentence_pair("A child is reading a book.", "A child is reading.")]
inputs = encode(weights, *batch(tokenizer, "nli", examples))
fit = load_checkpoint("SHOA-v1.15.2-shoa.zip", weights, task="nli", seed=15013)
labels, logits, path_weights = fit.predict(inputs)
print([NLI[i] for i in labels])
```

`fit.model` is a PyTorch [Adapter](MODEL.md). To continue training, call `fit.model.train()` and create a new optimizer. A checkpoint stores the model state and development decisions. It omits the optimizer moments, update counter and random generator states, so it cannot resume an interrupted update exactly. Refit the decision rule on development data if you change the weights.

## Replay a four-role fit

```bash
python benchmark/checkpoint_replay.py SHOA-v1.15.2-shoa.zip roberta-base --seed 15013
python benchmark/checkpoint_replay.py SHOA-v1.15.2-controls.zip roberta-base --arm TwoHopShift --seed 15013
```

The script rebuilds the original synthetic context, generates all 4,096 examples and runs the selected adapter. It sorts each context by the signs of the four roles before comparing the class IDs with [the archived predictions](benchmark/predictions.csv). Add `--strict` to fail if any class changes. The separate [score check](benchmark/four_way.py) uses saved predictions and needs no weights.

## Release checks

We checked the SHA-256 of every NPZ against its training record. On CPU, we ran the first 16 cached test examples for each fit, using test A for the controlled tasks and MNLI mismatched for NLI. The original implementation and the public adapter returned identical output tensors. All 12,480 class decisions matched the archived GPU decisions. This count includes repeated inputs across fits.

We also checked the tokenizer, span assignments and features on the first 32 rows of ten input sets. The 320 rows covered MNLI and ANLI separately, the other five corpus tasks and the three controlled text tasks. The generated four-role fields, group IDs and labels matched both original test splits.

The commands above recompute the encoder on CPU. With PyTorch 2.15.0 and seed 15013, we obtained the following results.

| Fit | Split | Correct on CPU | Correct in archive | Changed class IDs |
|---|---|---:|---:|---:|
| SHOA | A | 1,879 / 2,048 | 1,879 / 2,048 | 0 |
| SHOA | B | 1,914 / 2,048 | 1,914 / 2,048 | 0 |
| TwoHopShift | A | 1,024 / 2,048 | 1,024 / 2,048 | 12 |
| TwoHopShift | B | 1,024 / 2,048 | 1,024 / 2,048 | 8 |

The 20 changes for TwoHopShift occurred where the two archived logits differed by less than 0.0041. Reusing the original GPU encoder outputs reduced the count to four. The two encoder implementations produced identical tensors on the same CPU. The remaining differences are consistent with rounding in the adapter across devices. The [original GPU replay](results/experiments/README.md#four-role-replay) and the CPU comparison above are separate checks.

## Training settings

Each row represents six fits per operator. The seeds were 15013, 15031, 15053, 15073, 15091 and 15107. All operators used the same example order for each task and seed. One NLI fit pooled 32,768 MNLI and 12,288 ANLI training pairs.

| Task key | Input constructor in [features.py](shoa/features.py) | Classes | Train | Dev | Epochs | Updates |
|---|---|---:|---:|---:|---:|---:|
| `nli` | `sentence_pair(premise, hypothesis)` | 3 | 45,056 | 12,304 | 4 | 352 |
| `contract` | `contract(document, hypothesis)` | 3 | 7,191 | 1,037 | 6 | 90 |
| `sci` | `scirex(words, spans)` | 2 | 4,332 | 257 | 9 | 81 |
| `rams` | `rams(words, trigger, argument)` | 65 | 17,026 | 2,188 | 5 | 170 |
| `musique` | `musique(paragraphs, question)` | 2 | 39,876 | 1,228 | 3 | 234 |
| `support` | `support(paragraph, question)` | 2 | 24,879 | 24,546 | 3 | 147 |
| `cross` | [Four signed fields](benchmark/checkpoint_replay.py) | 2 | 7,168 | 1,024 | 9 | 126 |
| `rel` | Text pair and source, target, forward and reverse readings | 2 | 4,000 | 512 | 7 | 56 |
| `scope` | `events(premise, hypothesis, site)` | 2 | 4,000 | 512 | 9 | 72 |
| `event` | `events(premise, hypothesis)` | 3 | 4,032 | 792 | 8 | 64 |

For `nli` and `event`, the classes are entailment, neutral and contradiction in that order. ContractNLI uses entailment, not mentioned and contradiction. RAMS uses the sorted training vocabulary in `features.RAMS`. RAMS spans include their final token. SciREX takes half-open spans for material, method, task and metric. Both tasks require supplied spans. For binary classification, class 1 has the following meaning.

| Task | Positive class |
|---|---|
| `sci` | The candidate tuple is a relation. |
| `musique` | The question is answerable. |
| `support` | The paragraph supports the answer. |
| `cross` | The four-way score is positive. |
| `rel` | The selected fields have odd parity. |
| `scope` | The hypothesis contradicts the event. |

The original runs used PyTorch 2.9.1 with CUDA 12.8. All 12 RoBERTa blocks stayed frozen in FP16. The adapter used FP32 parameters, FP16 message rounding, two candidate orders, a 1.2 score margin and batches of 512. The final batch repeated examples with zero weight. The Adam update used a learning rate of 0.002, moments of 0.9 and 0.99, a denominator offset of 1e-7 before bias correction and loss scaling by 64.

Each file contains the original `prior` and `old` buffers, the 13 development costs and the fitted five-value [routing rule](shoa/policy.py). SciREX and paragraph support used a development F1 threshold. Other binary tasks used zero. Multiclass tasks used the largest fused logit. The order and protocol fields are hashes.
