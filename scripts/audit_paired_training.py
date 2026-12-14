"""Independent arithmetic audit for R37. No live model required."""

from collections import Counter, defaultdict
from itertools import combinations
from math import isclose, ceil
from r31_coverage import EV, ROOT, LABELS, read, lines, sha, require, save

R = EV / "r37"


def main():
    lock = read(R / "lock.json")
    for k, v in lock["files"].items():
        if not k.startswith("checkpoints/"):
            require(sha(ROOT / k) == v, k)
    preds = read(R / "predictions.json")
    results = read(R / "results.json")
    require(
        results["predictions_sha"] == sha(R / "predictions.json")
        and preds["lock"] == sha(R / "lock.json"),
        "predictions",
    )
    prev = read(EV / "r36/predictions.json")
    val = lines(R / "validation.jsonl")
    ids = [v["id"] + "#" + str(i) for v in val for i in range(len(v["tasks"]))]
    require(preds["ids"] == prev["ids"] + ids, "order")
    counts = 0
    summary = {}
    for k, m in preds["methods"].items():
        if k.startswith("C"):
            require(
                m["actions"][: -len(ids)] == prev["methods"]["B" + k[1:]]["actions"],
                "baseline",
            )
        for _, p, a in zip(preds["ids"], m["prob"], m["actions"], strict=True):
            require(
                len(p) == 3
                and all(0 <= x <= 1 for x in p)
                and isclose(sum(p), 1, abs_tol=2e-7),
                "probabilities",
            )
            require(LABELS[p.index(max(p))] == a, "action")
            counts += 1
        acts = dict(zip(ids, m["actions"][-len(ids) :], strict=True))
        summary[k] = {}
        for part, short in (("R37_short", True), ("R37_long", False)):
            families = defaultdict(list)
            for r in val:
                if (len(r["tasks"]) == 1) == short:
                    families[r["family"]].append(r)
            checks = defaultdict(list)
            outcomes = defaultdict(Counter)
            for fam in families.values():
                rows = []
                for req in fam:
                    targets = []
                    for i, t in enumerate(req["tasks"]):
                        a = acts[req["id"] + "#" + str(i)]
                        targets.append((t["action"], a))
                        checks["item"].append(a == t["action"])
                        checks["factor_" + t["factor"]].append(a == t["action"])
                        if t["action"] == "retrieve":
                            checks["retrieve_skip"].append(a == "skip")
                    rows.append(targets)
                    checks["exact"].append(all(y == a for y, a in targets))
                for u, v in combinations(rows, 2):
                    edge = list(zip(u, v, strict=True))
                    d = sum(x != y for (x, a), (y, b) in edge)
                    mode = ["zero", "one", "multi"][min(2, d)]
                    checks["pair_" + mode].append(
                        all(x == a and y == b for (x, a), (y, b) in edge)
                    )
                    for (x, a), (y, b) in edge:
                        key = "switch" if x != y else "keep"
                        checks[key].append(x == a and y == b)
                        checks[key + "_changed"].append(a != b)
                        checks[mode + "_" + key].append(x == a and y == b)
                        outcomes[mode + "_" + key][str(int(x == a) + int(y == b))] += 1
            for name, values in checks.items():
                result = results["paired"][part][name]
                require(
                    (sum(values), len(values)) == (result["correct"][k], result["n"]),
                    name,
                )
            summary[k][part] = outcomes
    times = read(R / "timings.json")
    total = 0
    for rep in range(3):
        reference = None
        for arm in ("C42", "J42"):
            record = times[arm]["runs"][rep]
            path = R / f"timing-{arm}-{rep}.json"
            data = read(path)
            require(
                record["sha"] == sha(path) and len(data["warm"]) == 4,
                "timing provenance",
            )
            requests = [r["id"] for r in data["hot"]]
            require(
                sorted(requests) == sorted(r["id"] for r in val), "request omissions"
            )
            if reference is not None:
                require(requests == reference, "order drift")
            reference = requests
            total += len(requests)
            for n, bin_ in record["bins"].items():
                ms = sorted(r["ms"] for r in data["hot"] if r["n"] == int(n))
                require(bin_["p95"] == ms[ceil(0.95 * len(ms)) - 1], "P95")
    save(
        R / "audit.json",
        dict(
            code=sha(__file__),
            predictions=counts,
            hot=total,
            baseline_regressions=len(prev["ids"]) * 3,
            correct_sides=summary,
        ),
    )
    print(counts, total)


if __name__ == "__main__":
    main()
