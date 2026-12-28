"""Regenerate the synthetic four-role task and score the released binary decisions."""

import argparse
import csv
import hashlib
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPLITS = {"train": (448, 1448321), "dev": (64, 1448351),
          "testA": (128, 15055733), "testB": (128, 15055747)}
SEEDS = (15013, 15031, 15053, 15073, 15091, 15107)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def generate(split):
    """Return the original [N, 4, 16] fields, binary labels and context IDs."""
    count, seed = SPLITS[split]
    rng = np.random.default_rng(seed)
    coef = np.random.default_rng(1407291).normal(size=(2, 10))
    signs = np.array(list(product([-1, 1], repeat=4)), np.float32)
    examples, labels, groups = [], [], []
    for j in range(count):
        base = rng.choice([-1., 1.], size=(4, 10)) * rng.uniform(.45, 1.35, size=(4, 10))
        if split == "testB":
            base *= np.linspace(1.5, .5, 10)[None, :]
        raw = np.round(base[None] * signs[:, :, None], 5).astype("f")
        a, b, c, d = raw.transpose(1, 0, 2)
        score = ((a * b * c * d) @ coef[0]
                 + .8 * (a * np.roll(b, 1, 1) * c * np.roll(d, -1, 1)) @ coef[1])
        require(np.all(score != 0), "Unexpected zero target margin")
        fresh = split.startswith("test")
        name = f"cross15-{split}-{j}" if fresh else f"cross14-{split}{j}"
        digest = hashlib.blake2b(name.encode(), digest_size=8).digest()
        order = np.arange(16) if fresh else rng.permutation(16)
        examples.extend(raw[order])
        labels.extend((score[order] > 0).astype("i"))
        groups.extend([int.from_bytes(digest, "little", signed=True)] * 16)
    order = rng.permutation(len(labels)) if split.startswith("test") else np.arange(len(labels))
    x = np.zeros((len(labels), 4, 16), "f")
    x[:, :, :10] = np.array(examples)[order]
    x[:, :, 12:] = np.eye(4)
    return x, np.array(labels, "i")[order], np.array(groups, "i8")[order]


def ordered_targets(split):
    x, y, groups = generate(split)
    # Bit j is one when the first scalar in role j is positive.
    signs = np.sign(x[:, :, 0]).astype(int)
    code = ((signs + 1) // 2) @ np.array([1, 2, 4, 8])
    ix = np.lexsort((code, groups)).reshape(-1, 16)
    require(np.all(groups[ix] == groups[ix[:, :1]]), "Broken context assignment")
    require(np.all(code[ix] == np.arange(16)), "Missing sign combination")
    canonical = x[ix, :, :10] * signs[ix, :, None]
    require(np.all(canonical == canonical[:, :1]), "Fields differ within context")
    parity = signs[ix].prod(-1)
    target = y[ix]
    require(np.all(2 * target - 1 == (2 * target[:, :1] - 1) * parity), "Parity mismatch")
    return target


def rows(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def replay():
    targets = {"cross_" + s: ordered_targets(s) for s in ("testA", "testB")}
    expected = {(d["panel"], d["arm"], int(d["seed"])): d
                for d in rows(HERE.parent / "results/v1.15/seed_scores.csv")
                if d["panel"] in targets}
    require(len(expected) == 156, "Expected two panels, thirteen operators and six seeds")
    by_arm = {}
    complete = {panel: np.ones(128, dtype=bool) for panel in targets}
    for row in rows(HERE / "predictions.csv"):
        panel, arm = row["panel"], row["arm"]
        reference = expected.pop((panel, arm, int(row["seed"])))
        packed = np.frombuffer(bytes.fromhex(row["prediction_masks"]), dtype=np.uint8)
        pred = np.unpackbits(packed, bitorder="little").reshape(128, 16)
        ok = pred == targets[panel]
        exact = ok.all(1)
        if arm == "SHOA":
            complete[panel] &= exact
        for metric, score in (("accuracy", ok.mean()), ("group_accuracy", exact.mean())):
            require(abs(float(reference[metric]) - score) < 1e-10, f"{panel} {arm} {metric}")
        by_arm.setdefault(arm, []).append((ok.mean(), exact.mean()))
    require(not expected, "Missing predictions")
    print(f"{'Configuration':16s} {'Accuracy':>11s} {'Exact context':>15s}")
    for arm, values in by_arm.items():
        acc, exact = np.mean(values, axis=0)
        print(f"{arm:16s} {acc:11.2%} {exact:15.2%}")
    robust = sum(int(v.sum()) for v in complete.values())
    require(robust == 205, "Unexpected all-seed context count")
    print(f"SHOA correct on every combination in every seed: {robust}/256 contexts")


def features(split):
    x, y, _ = generate(split)
    a, b, c, d = x[:, :, :10].transpose(1, 0, 2)
    # The second stage can still access c and d. Only the first pair is compressed.
    packet = np.concatenate([a * np.roll(b, j, 1) for j in (0, 1, -1)], axis=1)
    require(packet[0].nbytes == 120, "Expected a 120-byte intermediate")
    right = np.concatenate([c * np.roll(d, -j, 1) for j in (0, 1, -1)], axis=1)
    return (packet * right).astype("d"), y.astype("d")


def probe():
    """Fit the separate two-stage diagnostic with its original optimization schedule."""
    x, y = features("train")
    tests = [features(split) for split in ("testA", "testB")]
    results = []
    for seed in SEEDS:
        w = np.zeros(30)
        rng = np.random.default_rng(seed)
        for _ in range(32):
            for idx in rng.permutation(len(x)).reshape(-1, 128):
                f = x[idx]
                p = 1 / (1 + np.exp(-np.clip(f @ w, -50, 50)))
                w -= .18 * (f.T @ (p - y[idx]) / len(idx) + .0002 * w)
        results.append([np.mean((f @ w > 0) == t) for f, t in tests])
    a, b = np.mean(results, axis=0)
    print(f"Separate two-stage diagnostic, unmatched budget: A {a:.4%}, B {b:.4%}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--probe", action="store_true", help="Also fit the CPU two-stage diagnostic")
    if cli.parse_args().probe:
        probe()
    replay()
