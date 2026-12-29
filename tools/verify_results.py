"""Verify the published SHOA tables with the Python standard library."""

import csv
import hashlib
import math
from itertools import product
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1] / "results"
# Each family includes all panels, controls and distinct endpoints in its run.
GRIDS = {
    "v1.13": (12, 8, 280),
    "v1.14": (19, 10, 549),
    "v1.15": (22, 13, 840),
    "v1.15/w8": (2, 5, 24),
    "v1.15/w32": (2, 5, 24),
}
CROSS = ("cross_testA", "cross_testB")
NEW = CROSS + ("event_testC", "event_testD", "newnli_test")
NLI = ("mnli_test", "anli_test", "sick_test", "snli_test", "xnli_test", "newnli_test")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def near(x, y):
    check(math.isclose(float(x), float(y), rel_tol=1e-9, abs_tol=1e-11),
          f"Values differ: {x} and {y}")


def read(folder, stem):
    with (folder / (stem + ".csv")).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def panel(row):
    return row["task"] + "_" + row["split"]


def value(row, metric):
    return float(row["mean"] if metric == row["metric"] else row[metric])


def p_two_sided_t5(t):
    """Two-tailed Student t probability for five degrees of freedom.

    Substituting x = sqrt(5) tan(theta) gives a density proportional to
    cos(theta)^4. Integrate its cosine expansion on the central interval.
    """
    a = math.atan(abs(t) / math.sqrt(5))
    central = 2 * a + 4 * math.sin(2 * a) / 3 + math.sin(4 * a) / 6
    return max(0.0, 1 - central / math.pi)


def verify_files():
    hashes = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    files = {f.relative_to(ROOT).as_posix() for f in ROOT.rglob("*.csv")}
    check(len(files) == len(hashes) == 14 + len(STUDIES), "Unexpected result table count")
    for line in hashes:
        expected, name = line.split("  ", 1)
        check(name in files, f"Unexpected or duplicate filename {name}")
        files.remove(name)
        data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        check(hashlib.sha256(data).hexdigest() == expected, f"Changed file {name}")


def verify_contrast(row, ref, alt, family):
    metric = row["metric"]
    direction = -1 if metric == "nll" else 1
    gain = float(row["gain"])
    near(value(ref, metric), row["shoa"])
    near(value(alt, metric), row["baseline"])
    near(gain, direction * (value(ref, metric) - value(alt, metric)))
    check((row["primary"] == "True") == (metric == ref["metric"]), "Endpoint label")
    check(int(row["family"]) == family and row["df"] == "5", "Testing family")
    check(sum(int(row[k]) for k in ("wins", "losses", "ties")) == 6, "Seed counts")
    total = int(row["n"]) * 6
    fixed, hurt, right, wrong = (int(row[k]) for k in
                                 ("fixed", "damaged", "both_right", "both_wrong"))
    check(fixed + hurt + right + wrong == total, "Decision counts")
    near((fixed + right) / total, ref["accuracy"])
    near((hurt + right) / total, alt["accuracy"])
    se = float(row["se"])
    near(se, math.hypot(float(row["se_seed"]), float(row["se_group"])))
    lo, hi = float(row["lo95_sim"]), float(row["hi95_sim"])
    if row["testable"] == "True":
        check(se > 0 and lo < hi, "Invalid interval")
        near((lo + hi) / 2, gain)
        near(p_two_sided_t5(gain / se), row["p_raw"])
        near(p_two_sided_t5((hi - lo) / (2 * se)), .05 / family)
    else:
        check((lo, hi) == (-math.inf, math.inf), "Untestable interval")
        near(row["p_raw"], 1)
    near(min(1, float(row["p_raw"]) * family), row["p_adj"])
    check((row["win95"] == "True") == (lo > 0), "Win flag")
    check((row["loss95"] == "True") == (hi < 0), "Loss flag")


def verify_seeds(folder, scores):
    rows = read(folder, "seed_scores")
    ids = (15013, 15031, 15053, 15073, 15091, 15107)
    index = {(r["panel"], r["arm"], int(r["seed"])): r for r in rows}
    check(len(index) == len(rows) == 6 * len(scores), "Seed grid")
    for key, avg in scores.items():
        runs = [index[key + (seed,)] for seed in ids]
        for col, field in [("score", "mean"), ("nll", "nll"),
                           ("accuracy", "accuracy"), ("group_accuracy", "group_accuracy")]:
            near(mean(float(r[col]) for r in runs), avg[field])
        near(stdev(float(r["score"]) for r in runs), avg["sd"])
    return index


def summarize(folder, scores, tests, panels, arms, seeds):
    key = [r for r in tests if r["primary"] == "True"]
    primary = {panel(r) for r in key if r["confirmatory"] == "True"}
    check(primary == set(CROSS + ("mnli_test", "anli_test", "newnli_test", "contract_test")),
          "Unexpected confirmatory set")
    wins = {p for p in panels if all(r["win95"] == "True" for r in key if panel(r) == p)}
    check(not wins and sum(r["win95"] == "True" for r in key) == 22, "Win totals")
    print(f"  Splits with significant gains over all controls: {len(wins & primary)}/{len(primary)}"
          f" prespecified splits, {len(wins)}/{len(panels)} overall")
    for p in NEW:
        row = next(r for r in key if panel(r) == p and r["arm"] == "NoPacket")
        check(row["wins"] == "6" and row["win95"] == "True", f"NoPacket: {p}")
        print(f"  {p} vs NoPacket: {float(row['gain'])*100:+.2f} pp,"
              f" adjusted p = {float(row['p_adj']):.5f}")
    for k in ("mean", "group_accuracy"):
        val = mean(float(scores[p, "SHOA"][k]) for p in CROSS)
        print(f"  Cross A/B, SHOA {k}: {val:.2%}")
    gaps = []
    for p in panels:
        best = max(float(scores[p, a]["mean"]) for a in arms)
        gaps.append(100 * (best - float(scores[p, "SHOA"]["mean"])))
    print(f"  Largest gap between SHOA and the best mean on any split: {max(gaps):.3f} points")
    rows = read(folder, "components")
    check(len(rows) == len(panels) * 2 * 6, "Pathway rows")
    for r in rows:
        entry = seeds[r["panel"], r["arm"], int(r["seed"])]
        near(r["final_score"], entry["score"])
        near(int(r["final"]) / int(r["n"]), entry["accuracy"])
        for start, end, name in [("mid", "high", "cross"), ("high", "final", "policy"),
                                 ("low", "final", "net")]:
            check(int(r[end]) - int(r[start]) == int(r[name + "_fixes"]) -
                  int(r[name + "_harms"]), "Pathway count mismatch")
    nli = [r for r in rows if r["panel"] in NLI and r["arm"] == "SHOA"]
    mid, high, final = [sum(int(r[k]) for r in nli) for k in ("mid", "high", "final")]
    print(f"  Correct NLI predictions: base {mid}, residual {high}, selected {final}")


def verify_grid(name, panel_count, arm_count, family):
    folder = ROOT / name
    rows = read(folder, "means")
    scores = {(panel(r), r["arm"]): r for r in rows}
    panels = {p for p, _ in scores}
    arms = {a for _, a in scores}
    check(len(panels) == panel_count and len(arms) == arm_count, "Grid dimensions")
    check(len(scores) == len(rows) == panel_count * arm_count, "Missing or duplicate score")
    tests = read(folder, "comparisons")
    expected = {(p, a, k) for p in panels for a in arms - {"SHOA"}
                for k in {"accuracy", "nll", "group_accuracy", scores[p, "SHOA"]["metric"]}}
    check(len(expected) == len(tests) == family, "Missing or duplicate contrasts")
    for r in tests:
        p, a = panel(r), r["arm"]
        expected.remove((p, a, r["metric"]))
        verify_contrast(r, scores[p, "SHOA"], scores[p, a], family)
    seeds = verify_seeds(folder, scores) if name.startswith("v1.15") else None
    print(f"{name}: {len(scores)} means and {family} contrasts verified")
    if name == "v1.15":
        summarize(folder, scores, tests, panels, arms, seeds)


STUDIES = {
    "scores": 12120, "contrasts": 3616, "diagnostics": 5624, "wanli_confusion": 144,
    "ranking": 2, "classifiers": 36, "class_recall": 96, "classifier_overlap": 18,
    "four_role_scores": 312, "four_role_contrasts": 96, "four_role_checks": 4,
    "relay_cells": 2916, "relay_contexts": 10368, "relay_ranks": 54,
    "relay_factors": 29, "relay_confidence": 20, "paths": 42, "selection_bounds": 1,
    "policy_scores": 546, "policy_contrasts": 168,
}
SEEDS = ("15013", "15031", "15053", "15073", "15091", "15107")


def study(name):
    rows = read(ROOT / "experiments", name)
    check(len(rows) == STUDIES[name], f"Unexpected row count in {name}")
    return rows


def verify_interval(r, family):
    gain = float(r["delta_pp"])
    if "se_pp" in r:
        low, high, se = (float(r[k]) for k in ("lower_pp", "upper_pp", "se_pp"))
        check(int(r["multiplicity"]) == family, "Contrast family")
    else:
        low, high, se = (float(r[k]) for k in ("low_pp", "high_pp", "paired_se_pp"))
        check(int(r["family"]) == family, "Contrast family")
    near((low + high) / 2, gain)
    near(min(1., family * float(r["p"])), r["p_adjusted"])
    if se > 1e-9:
        near(p_two_sided_t5(gain / se), r["p"])
        near(p_two_sided_t5((high - low) / (2 * se)), .05 / family)
    else:
        near(r["p"], 1)


def factorial(label):
    name, factors = label.split("_effect_")
    keys = ("rank", "orientation") if name == "E" else tuple("QSVD")
    axes = [keys.index(key) for key in factors.split("_")]
    for bits in product("01", repeat=len(keys)):
        sign = (-1) ** sum(bits[i] == "0" for i in axes)
        yield name + "".join(bits), sign / 2 ** (len(keys) - len(axes))


def verify_interventions():
    scores = {}
    for r in study("scores"):
        key = r["panel"], r["endpoint"], r["arm"], r["seed"]
        check(key not in scores and r["seed"] in SEEDS, f"Unexpected run {key}")
        near(int(r["correct"]) / int(r["n"]), r["accuracy"])
        if r["metric"] == "accuracy":
            near(r["score"], r["accuracy"])
        scores[key] = r
    tests = study("contrasts")
    check(sum(r["primary"] == "True" for r in tests) == 4, "Primary set")
    check(sum(r["right"].startswith("B_") for r in tests) == 288, "Transfer set")
    for r in tests:
        key = r["panel"], r["endpoint"]

        def runs(arm):
            return [scores[key + (arm, seed)] for seed in SEEDS]

        def average(arm):
            return mean(float(t["score"]) for t in runs(arm))

        if r["left"]:
            for side in ("left", "right"):
                near(average(r[side]), r[side + "_score"])
            gain = float(r["left_score"]) - float(r["right_score"])
            net = sum(int(a["correct"]) - int(b["correct"])
                      for a, b in zip(runs(r["left"]), runs(r["right"])))
            check(net == int(r["corrected"]) - int(r["damaged"]), "Intervention counts")
        else:
            gain = sum(weight * average(arm) for arm, weight in factorial(r["contrast"]))
        near(100 * gain, r["delta_pp"])
        verify_interval(r, 4 if r["primary"] == "True" else len(tests))

    matrices = {}
    labels = ("entailment", "neutral", "contradiction")
    for r in study("wanli_confusion"):
        key = "fresh_test", r["endpoint"], r["arm"], r["seed"]
        matrices.setdefault(key, {})[r["label"]] = r
    check(len(matrices) == 48, "WANLI matrix count")
    for key, matrix in matrices.items():
        check(sum(int(matrix[i][j]) for i in labels for j in labels) == 4830, "WANLI total")
        check(sum(int(matrix[i][i]) for i in labels) == int(scores[key]["correct"]),
              "WANLI diagonal")
    for r in study("diagnostics"):
        near(int(r["joint_correct"]) / (6 * int(r["n"])), r["accuracy"])
    for r in study("ranking"):
        check(int(r["exact"]) <= int(r["near_tie"]) <= int(r["n"]), "Ranking ties")
    print("E1 and E2: 3,616 contrasts, 48 confusion matrices and 5,624 subgroup scores")


def verify_controls():
    for r in study("classifiers"):
        verify_interval(r, 36)
        near(100 * (float(r["shoa"]) - float(r["other"])), r["delta_pp"])
        near(100 * (int(r["fixes"]) - int(r["harms"])) / int(r["rows_including_seeds"]),
             r["delta_pp"])
    for r in study("class_recall"):
        near(100 * (float(r["shoa_recall"]) - float(r["reference_recall"])), r["delta_pp"])
    for r in study("classifier_overlap"):
        check(int(r["n"]) * 6 == int(r["repeated_decisions"]), "Classifier totals")

    rows = study("four_role_scores")
    scores = {(r["panel"], r["model"], r["seed"]): r for r in rows}
    check(len(scores) == len(rows), "Duplicate four-role run")
    for (split, model, seed), r in scores.items():
        if split == "pooled":
            for metric in ("accuracy", "all16"):
                near(mean(float(scores[p, model, seed][metric]) for p in ("iid", "ood", "noise")),
                     r[metric])
    tests = sorted(study("four_role_contrasts"), key=lambda t: float(t["p"]))
    holm = 0.
    for i, r in enumerate(tests):
        verify_interval(r, 96)
        holm = min(1., max(holm, (96 - i) * float(r["p"])))
        near(holm, r["p_holm"])
        p, m = r["panel"], r["metric"]
        diff = [float(scores[p, "SHOA", s][m]) - float(scores[p, r["control"], s][m])
                for s in SEEDS]
        near(100 * mean(diff), r["delta_pp"])
    for r in study("four_role_checks"):
        near(r["hidden_D_accuracy"], .5)
        near(r["no_packet_accuracy"], .5)
        check(int(r["fixed_query_disagreements"]) == 0, "Fixed-query replay")
    print("Controls: 36 classifier comparisons and 96 four-role comparisons")


def verify_relays():
    ranks = {(r["d"], r["k"], r["partition"]): int(r["min_width"])
             for r in study("relay_ranks")}
    cells = study("relay_cells")
    keys = set()
    for r in cells:
        key = tuple(r[k] for k in ("d", "k", "partition", "alignment",
                                    "precision", "training", "offset"))
        check(key not in keys, "Duplicate relay setting")
        keys.add(key)
        width = int(r["width"])
        check(width == ranks[key[:3]] + int(r["offset"]), "Message width")
        size = {"int8": width + 2, "fp16": 2 * width, "fp32": 4 * width}
        check(int(r["packet_bytes"]) == size[r["precision"]], "Packet size")
        check(int(r["fits"]) == 12 and int(r["decisions_with_reuse"]) == 3456, "Relay totals")
        near(float(r["early_pct"]) - float(r["late_pct"]), r["delta_pp"])
        near(float(r["early_nll"]) - float(r["late_nll"]), r["nll_delta"])
        net = int(r["fixes"]) - int(r["harms"])
        halves = int(r["half_gains"]) - int(r["half_losses"])
        near(100 * (net + halves / 2) / 3456, r["delta_pp"])
    gain = mean(float(r["delta_pp"]) for r in cells)
    ticks = [int(r["seed_" + s]) for r in study("relay_contexts") for s in SEEDS]
    near(100 * mean(ticks) / 324, gain)
    for r in study("relay_confidence"):
        if r["stratum"] == "overall":
            near(mean(float(c[r["network"] + "_pct"]) for c in cells), 100 * float(r["accuracy"]))
            near(mean(float(c[r["network"] + "_nll"]) for c in cells), r["nll"])
    for r in study("relay_factors"):
        near(float(r["early_pct"]) - float(r["late_pct"]), r["delta_pp"])
    print(f"E3: 2,916 settings and 34,992 fits, early minus late {gain:+.4f} pp")


def verify_selection():
    scores = {}
    paths = study("paths")
    for r in study("policy_scores"):
        key = r["panel"], r["method"], r["seed"]
        check(key not in scores, "Duplicate policy run")
        scores[key] = int(r["correct"])
        near(scores[key] / int(r["n"]), r["accuracy"])
    for r in paths:
        for method in ("L", "H0", "H", "original"):
            check(scores[r["panel"], method, r["seed"]] == int(r[method]), "Path score")
        check(int(r["H"]) - int(r["H0"]) ==
              int(r["interaction_fix"]) - int(r["interaction_harm"]), "Residual counts")
        check(int(r["original"]) - int(r["H"]) ==
              int(r["selector_fix"]) - int(r["selector_harm"]), "Selection counts")
    for r in study("policy_contrasts"):
        verify_interval(r, 2 if r["primary"] == "True" else 168)
        p = r["panel"]
        net = sum(scores[p, r["method"], s] - scores[p, r["reference"], s] for s in SEEDS)
        check(net == int(r["fixes"]) - int(r["harms"]), "Policy counts")
        near(100 * net / int(r["rows_including_seeds"]), r["delta_pp"])
    bound = {k: int(v) for k, v in study("selection_bounds")[0].items()}
    for field, label in (("n", "n"), ("H", "H"), ("original", "final"), ("hard_oracle", "hard")):
        check(sum(int(r[field]) for r in paths if r["panel"] in NLI) == bound[label], label)
    check(bound["hull"] == bound["n"] - bound["outside"] ==
          bound["final"] + bound["inside_but_missed"] ==
          bound["hard"] + bound["only_by_mixing"], "Selection bound")
    print("E4: 13 rules, 168 comparisons and the historical selection bound")


if __name__ == "__main__":
    verify_files()
    for grid, dims in GRIDS.items():
        verify_grid(grid, *dims)
    verify_interventions()
    verify_controls()
    verify_relays()
    verify_selection()
