"""Predict a three-way NLI label from a premise and a hypothesis."""

import argparse
import json

import torch

from .backbone import encode
from .checkpoint import SEEDS, backbone, load_checkpoint
from .features import NLI, batch, sentence_pair
from .model import ARMS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", help="SHOA or controls ZIP from v1.15.2")
    parser.add_argument("encoder", help="Directory with model.safetensors and tokenizer.json")
    parser.add_argument("premise")
    parser.add_argument("hypothesis")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument("--arm", choices=ARMS, default="SHOA")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if args.device == "cpu":
        torch.set_num_threads(1)
    weights, tokenizer = backbone(args.encoder, args.device)
    fit = load_checkpoint(args.archive, weights, task="nli", seed=args.seed, arm=args.arm)
    example = sentence_pair(args.premise, args.hypothesis)
    inputs = encode(weights, *batch(tokenizer, "nli", [example], args.device))
    labels, logits, mix = fit.predict(inputs)
    print(json.dumps({
        "arm": args.arm, "seed": args.seed, "label": NLI[labels[0]],
        "logits": dict(zip(NLI, logits[0].tolist())),
        "path_weights": dict(zip(("pair", "mixed", "residual"), mix[0].tolist())),
    }, indent=2))


if __name__ == "__main__":
    main()
