"""Regenerate the four-role labels and score the saved predictions."""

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
    print(f"All 16 predictions correct across all six SHOA runs: {robust}/256 contexts")


def replay_additional():
    """Rebuild the labels for all three panels and verify the context-level tests."""
    if __package__:
        from .relay import examples, TRAIN
    else:
        from relay import examples, TRAIN

    panel_names = ("iid", "ood", "noise")
    _, y = examples(10, 1, noisy=False, test_seed=26982511)
    parity = np.prod(list(product([-1, 1], repeat=4)), axis=1)
    labels = y[TRAIN:].reshape(3, 192, 1) * parity > 0
    saved = {}
    for r in rows(HERE / "replay_masks.csv"):
        key = r["arm"], r["panel"], int(r["seed"])
        require(key not in saved, "Duplicate replay masks")
        packed = np.frombuffer(bytes.fromhex(r["prediction_masks"]), dtype=np.uint8)
        saved[key] = np.unpackbits(packed, bitorder="little").reshape(192, 16)
    require(len(saved) == 252, "Expected 14 sets of masks per panel and seed")
    predictions = {arm: np.array([[saved[arm, p, s] for p in panel_names] for s in SEEDS])
                   for arm in sorted({k[0] for k in saved})}
    hidden = predictions.pop("HiddenD")
    require(np.array_equal(hidden[..., ::2], hidden[..., 1::2]), "Hidden role changed a label")
    require(np.array_equal(predictions["SHOA"], predictions["FixedQuery"]), "Query mismatch")

    folder = HERE.parent / "results" / "experiments"
    panels = {name: slice(i, i + 1) for i, name in enumerate(panel_names)}
    panels["pooled"] = slice(None)
    scores = {}
    for panel, ix in panels.items():
        for arm, pred in predictions.items():
            ok = pred[:, ix].reshape(6, -1, 16) == labels[ix].reshape(-1, 16)
            scores[panel, arm, "accuracy"] = ok.mean(axis=2)
            scores[panel, arm, "all16"] = ok.all(axis=2).astype(float)

    for r in rows(folder / "four_role_scores.csv"):
        for metric in ("accuracy", "all16"):
            run = scores[r["panel"], r["model"], metric][SEEDS.index(int(r["seed"]))]
            require(abs(run.mean() - float(r[metric])) < 1e-12, "Replay score mismatch")
    wins = 0
    for r in rows(folder / "four_role_contrasts.csv"):
        panel, other, metric = r["panel"], r["control"], r["metric"]
        diff = scores[panel, "SHOA", metric] - scores[panel, other, metric]
        # With equal-sized clusters the jackknife reduces to variance of the mean.
        seed_var = diff.mean(1).var(ddof=1) / len(SEEDS)
        context_var = diff.mean(0).var(ddof=1) / diff.shape[1]
        se = 100 * np.sqrt(seed_var + context_var)
        require(abs(se - float(r["paired_se_pp"])) < 1e-10, "Replay standard error")
        require((diff > 0).sum() == int(r["winning_seed_contexts"]), "Context wins")
        require((diff < 0).sum() == int(r["losing_seed_contexts"]), "Context losses")
        if panel == "pooled" and metric == "accuracy":
            wins += float(r["low_pp"]) > 0
    robust = int(scores["pooled", "SHOA", "all16"].all(axis=0).sum())
    require(wins == 9 and robust == 450, "Pooled replay totals")
    print(f"New contexts: all six runs correct on {robust}/576, higher accuracy than "
          f"{wins}/12 controls after adjustment")


def features(split):
    x, y, _ = generate(split)
    a, b, c, d = x[:, :, :10].transpose(1, 0, 2)
    # The second stage can still access c and d. Only the first pair is compressed.
    packet = np.concatenate([a * np.roll(b, j, 1) for j in (0, 1, -1)], axis=1)
    require(packet[0].nbytes == 120, "Expected a 120-byte intermediate")
    right = np.concatenate([c * np.roll(d, -j, 1) for j in (0, 1, -1)], axis=1)
    return (packet * right).astype("d"), y.astype("d")


def probe():
    """Fit a two-stage classifier using the original training schedule."""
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
    print(f"Two-stage classifier (separate compute budget): A {a:.4%}, B {b:.4%}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--probe", action="store_true", help="Also fit a two-stage classifier on CPU")
    if cli.parse_args().probe:
        probe()
    replay()
    replay_additional()
