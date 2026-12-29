"""Run a trained adapter on the original synthetic splits and compare class IDs."""

import argparse

import numpy as np
import torch

from four_way import HERE, generate, rows
from shoa.backbone import encode
from shoa.checkpoint import SEEDS, backbone, load_checkpoint
from shoa.features import batch
from shoa.model import ARMS


def context(weights, tokenizer, device):
    # The first row of the synthetic relation training set supplied the fixed context.
    left = ("Kelly and Blake at the barn recorded forward low low low, source low low low, "
            "reverse low low low, target low low low.")
    right = "Is parity odd for both endpoints and the forward link?"
    spans = [name + " low low low" for name in ("source", "target", "forward", "reverse")]
    return encode(weights, *batch(tokenizer, "rel", [(left, right, spans)], device))


def compare(fit, frozen, split, mask):
    x, y, group = generate(split)
    decisions = []
    for start in range(0, len(x), 512):
        fields = torch.as_tensor(x[start:start + 512], device=frozen[0].device)
        inputs = [v.expand(len(fields), *v.shape[1:]).contiguous() for v in frozen]
        inputs[4], inputs[5] = fields, torch.zeros_like(fields)
        decisions.append(fit.predict(inputs)[0])
    pred = np.concatenate(decisions)
    code = (x[:, :, 0] > 0).astype(int) @ np.array([1, 2, 4, 8])
    order = np.lexsort((code, group))
    archived = np.unpackbits(np.frombuffer(bytes.fromhex(mask), np.uint8), bitorder="little")
    if archived.shape != pred.shape:
        raise ValueError("Wrong prediction mask length")
    return len(y), int((pred == y).sum()), int((pred[order] != archived).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("encoder")
    parser.add_argument("--arm", default="SHOA", choices=ARMS)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--strict", action="store_true", help="Fail on any disagreement")
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(1)
    weights, tokenizer = backbone(args.encoder, args.device)
    frozen = context(weights, tokenizer, args.device)
    fit = load_checkpoint(args.archive, weights, task="cross", arm=args.arm, seed=args.seed)
    masks = {r["panel"]: r["prediction_masks"] for r in rows(HERE / "predictions.csv")
             if r["arm"] == args.arm and int(r["seed"]) == args.seed}
    differences = 0
    for split in ("testA", "testB"):
        n, correct, diff = compare(fit, frozen, split, masks["cross_" + split])
        print(f"{args.arm} {args.seed} {split}   {correct}/{n} correct   {diff} changes from archive")
        differences += diff
    if differences and args.strict:
        raise SystemExit("Predictions differ from the archived GPU run")


if __name__ == "__main__":
    main()
