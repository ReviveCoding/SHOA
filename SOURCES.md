# Data and model sources for SHOA v1.15.2

These checkpoints contain the adapters trained for the v1.15 study. Each file includes the learned tensors, two fixed SHOA projections, operator settings, development scores, a decision rule and two provenance hashes. The projections come from earlier SHOA experiments. The files contain no corpus rows, cached text representations, per-example predictions or RoBERTa parameters.

## Encoder

Download [RoBERTa-base](https://huggingface.co/FacebookAI/roberta-base) by Liu et al. (2019) separately. The model card lists the MIT license. The two files used here are [model.safetensors](https://huggingface.co/FacebookAI/roberta-base/resolve/main/model.safetensors) and [tokenizer.json](https://huggingface.co/FacebookAI/roberta-base/resolve/main/tokenizer.json). The example checks both files against the study hashes.

## Training data

The four controlled tasks use synthetic data. The other six adapters use the following corpora. The linked terms govern the source materials. Publishing these research adapters does not grant rights to redistribute the underlying texts or a blanket license for commercial use.

| Task | Source | Use in this study |
|---|---|---|
| `nli` | Williams, Nangia and Bowman (2018), [MultiNLI 1.0](https://courant.nyu.edu/~sbowman/multinli/) | Premise and hypothesis pairs. The [paper](https://aclanthology.org/N18-1101/) describes the different source licenses. [Parquet data](https://huggingface.co/datasets/nyu-mll/multi_nli) (revision prefix `da70db2af9d0`) |
| `nli` | Nie et al. (2020), [ANLI](https://github.com/facebookresearch/anli), Facebook, Inc. and its affiliates, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) | All three rounds, pooled with MNLI for training. [Parquet data](https://huggingface.co/datasets/facebook/anli) (revision prefix `8e4813d81f46`). Observe the noncommercial terms when using ANLI. |
| `sci` | Jain et al. (2020), [SciREX](https://github.com/allenai/SciREX/tree/master/scirex_dataset) | Four-entity candidates from annotated mentions. The project lists Apache 2.0. Source papers retain their own terms. |
| `contract` | Koreeda and Manning (2021), [ContractNLI](https://stanfordnlp.github.io/contract-nli/), Hitachi America, Ltd., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Three retrieved text windows per hypothesis. See the terms included in the dataset download. |
| `rams` | Ebner et al. (2020), [RAMS 1.0c](https://nlp.jhu.edu/rams/), annotations under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | Roles for supplied trigger and argument spans. The news text has separate rights. |
| `musique`, `support` | Trivedi et al. (2022), [MuSiQue-Full v1.0](https://github.com/StonyBrookNLP/musique), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Question answerability and paragraph support. The study used the Full files from [this snapshot](https://huggingface.co/datasets/voidful/MuSiQue/tree/a7d9f9adf6191604fc67cde318ee1a86fcf7babc). |

## Controlled tasks

- `cross` draws four signed ten-dimensional fields per context and enumerates all 16 sign assignments. The target combines aligned and shifted four-way products. The encoder sees one fixed synthetic text pair.
- `rel` asks for the parity of three binary fields out of four. Each field has three readings with controlled errors.
- `scope` uses two statements about opposite directions of the same action. Voice and negation vary independently.
- `event` crosses six premises with six hypotheses per context. The hypothesis can agree with an event, contradict it or describe an unstated event.

The [checkpoint guide](https://github.com/ReviveCoding/SHOA/blob/v1.15.2/CHECKPOINTS.md) gives the training settings, input format and evaluation commands.
