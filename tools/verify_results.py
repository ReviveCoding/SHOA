"""Verify the published SHOA tables with the Python standard library."""

import csv
import hashlib
import math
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
    check(len(files) == len(hashes) == 14, "Expected 14 result tables")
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


if __name__ == "__main__":
    verify_files()
    for grid, dims in GRIDS.items():
        verify_grid(grid, *dims)
