"""Training weights, development-only routing, and final classification.

The development grid and the asymmetric objective match v1.15. The gain and
harm scores were trained with positive labels weighted threefold. Treat them
as scores for this policy, not as calibrated probabilities.
"""

import numpy as np

# (low, middle, high, reward scale, harm multiplier)
GRID = [
    (0.0, 1.0, 0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0, 0.0),
    (0.25, 0.40, 0.35, 0.0, 0.0),
] + [
    (0.30, 0.36, 0.34, scale, harm)
    for scale in (3.0, 9.0, 22.0)
    for harm in (0.75, 1.35, 2.0)
]


def unpack(out, C):
    """Extract the three paths and four recovery/harm scores from Adapter.outputs."""
    z = out[:, : 3 * C].reshape(-1, 3, C)
    utility = out[:, 3 * C : 3 * C + 4]
    return z, np.tanh(0.5 * utility) * 0.5 + 0.5


def route(z, pr, rule):
    """Mix the branch logits using a frozen rule. Requires no labels or domains."""
    low, mid, high, scale, penalty = rule
    reward = pr[:, :2] - penalty * pr[:, 2:]
    advantage = np.column_stack((np.zeros(len(z), np.float32), reward))
    weight = np.exp(np.clip(scale * advantage, -16.0, 16.0))
    weight = weight * np.asarray([low, mid, high], np.float32)
    weight /= weight.sum(1, keepdims=True)
    return (weight[:, :, None] * z).sum(1), weight


def estimate(out, y, domain, C):
    """Fit on development scores. Domain IDs are contiguous integers from zero."""
    z, pr = unpack(out, C)
    idx = np.arange(len(y))
    yf = np.minimum(C - 1, y)
    valid = y < C
    bad = z[:, 0].argmax(1) != y
    rows = []
    for rule in GRID:
        value, _ = route(z, pr, rule)
        shifted = value - value.max(1, keepdims=True)
        nll = np.log(np.exp(shifted).sum(1)) - shifted[idx, yf]
        miss = value.argmax(1) != y
        cost = nll + 0.90 * miss + 1.20 * (~bad & miss) - 0.8 * (bad & ~miss)
        by = np.bincount(domain, weights=valid * cost) / np.maximum(
            1, np.bincount(domain, weights=valid)
        )
        rows.append(0.45 * by.mean() + 0.55 * by.max())
    best = int(np.argmin(rows))
    return np.array(GRID[best], np.float32), np.array(rows)


def train_weights(y, side, domain, C, t):
    """Training-only weights. For NLI, side is lexical overlap in [0, 1]."""
    if t == "nli":
        key = domain * 4 + np.minimum((side * 4).astype("i"), 3)
        cnt = np.bincount(key * C + y, minlength=8 * C).reshape(8, C).astype(float) + 12
        w = np.power(cnt.mean(1)[key] / cnt[key, y], 0.72)
        w *= np.sqrt(len(y) / (2 * np.bincount(domain)[domain]))
        return np.clip(w, 0.42, 3.3).astype(np.float32)
    exp = 0.55 if t in ("rams", "support") else 0.25 if t in ("sci", "contract") else 0.0
    cnt = np.maximum(np.bincount(y, minlength=C), 1)
    return ((cnt.mean() / cnt) ** exp)[y].astype(np.float32)


def cut(z, y):
    """Select the positive-class F1 threshold on binary development data."""
    diff = z[:, 1] - z[:, 0]
    order = np.argsort(-diff, kind="stable")
    scores = diff[order]
    positives = y[order].cumsum()
    f1 = 2 * positives / (y.sum() + 1 + np.arange(len(positives)))
    i = np.argmax(np.where(np.r_[scores[:-1] != scores[1:], True], f1, -1))
    return float(scores[i]) if i < len(positives) - 1 else -1.0e6


def classify(z, th=0.0):
    """Binary threshold or multiclass argmax, with one prediction per row."""
    if z.shape[1] == 2:
        return ((z[:, 1] - z[:, 0]) >= th).astype("i")
    return z.argmax(1).astype("i")
