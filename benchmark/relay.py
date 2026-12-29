"""Recompute the E3 paired analysis or train both networks for one setting."""

import argparse
import csv
import itertools
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

TABLES = Path(__file__).resolve().parents[1] / "results" / "experiments"
DIMS = (4, 8, 10, 16, 32, 64)
SEEDS = (15013, 15031, 15053, 15073, 15091, 15107)
TRAIN, TEST = 768, 192
PANELS = ("new_iid", "new_ood", "new_noise")


def rows(name):
    with (TABLES / (name + ".csv")).open(encoding="utf-8", newline="") as source:
        yield from csv.DictReader(source)


def coefficients(d, k):
    a, b = np.random.default_rng(1407291).normal(size=(2, d))
    return np.r_[a, .8 * b] if k else a + .8 * b


def min_width(d, k, pair):
    return d if pair == "AC" or not k else 2 * d - math.gcd(d, k)


def ranks(d, k, pair):
    """Form the coefficient matrix only on occupied row and column indices."""
    order = {"AB": (0, 1, 2, 3), "AC": (0, 2, 1, 3), "AD": (0, 3, 1, 2)}[pair]
    terms = []
    for shift in ([0, k] if k else [0]):
        for i in range(d):
            term = i, (i - shift) % d, i, (i + shift) % d
            terms.append(tuple(term[j] for j in order))
    left = sorted({t[:2] for t in terms})
    right = sorted({t[2:] for t in terms})
    matrix = np.zeros((len(left), len(right)))
    jac = np.zeros((len(left), 2 * d))
    weights = coefficients(d, k)
    if np.any(weights == 0):
        raise ValueError("Zero coefficient")
    if pair == "AC" and 2 * k == d:
        # At a half turn both terms use diagonal right products.
        w = [Fraction(float(v)) for v in weights]
        if any(w[i] * w[i + k] == w[d + i] * w[d + i + k] for i in range(k)):
            raise ValueError("Singular half-turn block")
    for term, weight in zip(terms, weights):
        matrix[left.index(term[:2]), right.index(term[2:])] += weight
    for i, (u, v) in enumerate(left):
        jac[i, u] = jac[i, d + v] = 1
    return np.linalg.matrix_rank(matrix), np.linalg.matrix_rank(matrix.T @ jac)


def paired_analysis():
    pairs = [(d, k) for d in DIMS for k in (0, 1, d // 2)]
    index = {(d, k, p) for d, k in pairs for p in ("AB", "AC", "AD")}
    for row in rows("relay_ranks"):
        key = int(row["d"]), int(row["k"]), row["partition"]
        index.remove(key)
        flat, differential = ranks(*key)
        if (flat != int(row["flattening_rank"]) or
                differential != int(row["differential_rank"]) or
                differential != min_width(*key) or differential != int(row["min_width"])):
            raise ValueError(f"Rank mismatch for {key}")
    if index:
        raise ValueError(f"Missing rank checks for {index}")

    # One tick is half of one correct decision among 162 settings.
    ticks = {(int(r["d"]), int(r["k"]), r["panel"], int(r["context"])):
             [int(r[f"seed_{s}"]) for s in SEEDS] for r in rows("relay_contexts")}
    data = [ticks[d, k, p, j] for d, k in pairs for p in PANELS for j in range(TEST)]
    gain = np.array(data).T.reshape(6, 18, 3, TEST) / 324
    by_seed = gain.mean(axis=(1, 2, 3))
    signs = np.array(list(itertools.product((-1, 1), repeat=6)))
    p = np.mean(np.abs(signs @ by_seed) >= abs(by_seed.sum()) - 1e-13)

    # Resample seeds together, then contexts within each (d, k, panel).
    rng = np.random.default_rng(84160599)
    draws = []
    for _ in range(64):
        sample = gain[rng.integers(6, size=(64, 6))].mean(axis=1)
        indices = rng.integers(TEST, size=sample.shape)
        draws.extend(np.take_along_axis(sample, indices, axis=3).mean(axis=(1, 2, 3)))
    lo, hi = np.percentile(draws, [2.5, 97.5]) * 100
    return 100 * by_seed.mean(), lo, hi, p


def examples(d, k, noisy, test_seed=98246179):
    """Draw one training set and three test panels under the same coefficients."""
    inputs, targets = [], []
    for j, size in enumerate((TRAIN, TEST, TEST, TEST)):
        rng = np.random.default_rng([test_seed if j else 26982511, j, d, k])
        shape = (4, size, d)
        x = rng.choice([-1., 1.], shape) * rng.uniform(.45, 1.35, shape)
        if j == 2:
            x *= np.linspace(1.5, .5, d)
        x = np.round(x, 5)
        a, b, c, h = x
        features = [a * np.roll(b, v, 1) * c * np.roll(h, -v, 1)
                    for v in ([0, k] if k else [0])]
        targets.append(np.sign(np.concatenate(features, 1) @ coefficients(d, k)))
        if j == 3 or (j == 0 and noisy):
            if not j:
                rng = np.random.default_rng([4539182, d, k])
            x *= np.clip(1 + .1 * rng.normal(size=shape), .7, 1.3)
        inputs.append(x)
    return np.concatenate(inputs, 1), np.concatenate(targets).astype("f")


def factors(x, pair, shifts=None, maps=None):
    a, b, c, h = x
    if maps is None:
        products = [(np.roll(b, v, 1), np.roll(h, -v, 1)) for v in shifts]
    else:
        products = [(b, h), (b @ maps[0], h @ maps[1])]
    if pair == "AB":
        left, right = [a * u for u, v in products], [c * v for u, v in products]
    elif pair == "AD":
        left, right = [a * v for u, v in products], [c * u for u, v in products]
    else:
        left, right = [a * c], [u * v for u, v in products]
    return tuple(np.ascontiguousarray(np.concatenate(z, 1), dtype="f") for z in (left, right))


def map_gradient(x, pair, maps, dl, dr):
    a, b, c, h = x
    d = a.shape[1]
    if pair == "AB":
        u, v = dl[:, d:] * a, dr[:, d:] * c
    elif pair == "AD":
        u, v = dr[:, d:] * c, dl[:, d:] * a
    else:
        u, v = dr[:, d:] * (h @ maps[1]), dr[:, d:] * (b @ maps[0])
    return b.T @ u, h.T @ v


def transmit(p, precision):
    if precision == "fp16":
        return p.astype("f2").astype("f")
    if precision == "int8":
        scale = np.maximum(np.abs(p).max(axis=1, keepdims=True) / 127, 2.**-23)
        scale = scale.astype("f2").astype("f")
        return np.rint(p / scale).clip(-127, 127) * scale
    if precision != "fp32":
        raise ValueError(f"Unknown precision {precision}")
    return p


def fit(x, y, pair, shifts, width, seed, late, precision):
    d = x.shape[-1]
    rng = np.random.default_rng(seed)
    count = len(shifts) if shifts else 2
    sizes = [d if pair == "AC" else d * count, d * count]
    w, u = [rng.normal(0, .7 / math.sqrt(n), (n, width)).astype("f") for n in sizes]
    scale = 1. / math.sqrt(width)
    maps = []
    if shifts:
        left, right = factors(x[:, :TRAIN], pair, shifts)
    else:
        x = np.ascontiguousarray(x, dtype="f")
        init = np.random.default_rng([seed, 811019, d])
        maps = [init.normal(0, 1 / math.sqrt(d), (d, d)).astype("f") for _ in range(2)]
    states = [(v, np.zeros_like(v), np.zeros_like(v)) for v in [w, u] + maps]
    for epoch in range(12):
        for idx in rng.permutation(TRAIN).reshape(-1, 128):
            if maps:
                batch = x[:, idx, :]
                a, b = factors(batch, pair, maps=maps)
            else:
                a, b = left[idx], right[idx]
            p, q = transmit(a @ w, precision), b @ u
            t = np.tanh(p * q if late else p)
            z = (t if late else t * q).sum(1) * scale
            target = y[idx]
            denom = 1 + np.exp(np.clip(target * z, -50, 50))
            g = ((-scale / len(idx)) * target / denom)[:, None]
            # Use the identity derivative through packet rounding.
            if late:
                h = g * (1 - t * t)
                dp, dq = h * q, h * p
            else:
                dp, dq = (g * q) * (1 - t * t), g * t
            grads = [a.T @ dp, b.T @ dq]
            if maps:
                grads.extend(map_gradient(batch, pair, maps, dp @ w.T, dq @ u.T))
            for (param, first, second), grad in zip(states, grads):
                first *= .9
                first += .1 * grad
                second *= .99
                second += .01 * grad**2
                param -= (.014 / (1 + epoch * .08)) * first / (np.sqrt(second) + 1e-7)

    a, b = factors(x[:, TRAIN:], pair, shifts, maps or None)
    p, q = transmit(a @ w, precision), b @ u
    logits = (np.tanh(p * q) if late else np.tanh(p) * q).sum(1) * scale
    return logits.astype(float) * y[TRAIN:]


def refit(row):
    d, k = int(row["d"]), int(row["k"])
    x, y = examples(d, k, row["training"] == "noisy")
    shifts = {"known": [0, k] if k else [0], "candidate": [0, 1, -1, d // 2],
              "learned": None}[row["alignment"]]
    for network in ("early", "late"):
        margins = np.stack([fit(x, y, row["partition"], shifts, int(row["width"]),
                                seed, network == "late", row["precision"]) for seed in SEEDS])
        accuracy = 50 * (1 + np.sign(margins).mean())
        loss = np.logaddexp(0., -margins).mean()
        yield network, accuracy, loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=int, metavar="ROW",
                        help="Refit one row of relay_cells.csv, counting from 1 after the header")
    args = parser.parse_args()
    if args.fit is None:
        gain, low, high, p = paired_analysis()
        np.testing.assert_allclose([gain, low, high, p],
                                   [1.93455925, 1.80898863, 2.06047593, .03125], atol=1e-7)
        print("Verified 54 ranks and 10,368 paired contexts")
        print(f"Early minus late: {gain:+.4f} pp, 95% interval [{low:.4f}, {high:.4f}], p = {p}")
    else:
        settings = list(rows("relay_cells"))
        if not 1 <= args.fit <= len(settings):
            parser.error(f"Choose a row from 1 through {len(settings)}")
        row = settings[args.fit - 1]
        print(", ".join(f"{key}={row[key]}" for key in list(row)[:8]))
        for network, acc, loss in refit(row):
            ref = float(row[network + "_pct"]), float(row[network + "_nll"])
            print(f"{network} accuracy {acc:.5f}%, NLL {loss:.6f} "
                  f"(archive {ref[0]:.5f}%, {ref[1]:.6f})")


if __name__ == "__main__":
    main()
