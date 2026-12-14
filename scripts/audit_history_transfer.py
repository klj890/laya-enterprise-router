"""Independent arithmetic and post-confirmation diagnostics. No model loading."""

from collections import Counter, defaultdict
from itertools import combinations
from math import ceil, isclose
from r31_coverage import LABELS, EV, read, require, save, sha, lines

R = EV / "r36"


def bucket(t):
    if t["action"] == "retrieve":
        return "invalid_value" if t["has_value"] == 1 else "no_value"
    if t["execution"] == "direct":
        return "sufficient" if t["valid"] == 1 else "direct_other"
    return t["execution"]


def historical_pairs(pred):
    archive = EV / "history-supplement"
    families = defaultdict(list)
    for r in lines(archive / "requests.jsonl"):
        families[r["family"]].append(r)
    summary = {}
    for name, m in pred["methods"].items():
        act = dict(zip(pred["ids"], m["actions"], strict=True))
        counts = Counter()
        for rows in families.values():
            (base,) = [r for r in rows if r["condition"] == "effective"]
            a = base["tasks"][0]["action"]
            x = act[base["id"] + "#0"]
            for r in rows:
                if r is base:
                    continue
                b = r["tasks"][0]["action"]
                y = act[r["id"] + "#0"]
                k = "keep" if a == b else "switch"
                counts[k] += 1
                counts[k + "_both"] += int((a, b) == (x, y))
                counts[k + "_changed"] += int(x != y)
        summary[name] = dict(counts)
    require(
        summary["A42"]
        == read(archive / "supplement.json")["stats"]["M0"]["relative_to_effective"],
        "old pairs",
    )
    return summary


def main():
    pred = read(R / "predictions.json")
    results = read(R / "results.json")
    require(
        results["predictions_sha"] == sha(R / "predictions.json"), "results provenance"
    )
    require(not results["archive_drift"], "archive mismatch")
    val = lines(R / "validation.jsonl")
    ids = pred["ids"]
    count = 0
    for m in pred["methods"].values():
        for _, p, a in zip(ids, m["prob"], m["actions"], strict=True):
            require(
                len(p) == 3
                and all(0 <= x <= 1 for x in p)
                and isclose(sum(p), 1, abs_tol=2e-7),
                "invalid probability",
            )
            require(a == LABELS[p.index(max(p))], "argmax")
            count += 1
    out = {}
    actual = [r["id"] + "#" + str(i) for r in val for i in range(len(r["tasks"]))]
    require(ids[-len(actual) :] == actual and len(set(actual)) == 594, "alignment")
    for part, short in (("new_short", True), ("new_long", False)):
        families = defaultdict(list)
        for r in val:
            if (len(r["tasks"]) == 1) == short:
                families[r["family"]].append(r)
        grouped = defaultdict(Counter)
        tags = defaultdict(list)
        items = {}
        for family in families.values():
            for r in family:
                for i, t in enumerate(r["tasks"]):
                    k = r["id"] + "#" + str(i)
                    items[k] = t
                    grouped[t["q"]][t["action"]] += 1
                    tags[bucket(t)].append(k)
        cap = sum(max(c.values()) for c in grouped.values())
        out[part] = dict(n=len(items), question_only_ceiling=cap, methods={})
        for method, m in pred["methods"].items():
            acts = dict(zip(actual, m["actions"][-len(actual) :], strict=True))
            ok = {k: acts[k] == v["action"] for k, v in items.items()}
            counter = defaultdict(list)
            for family in families.values():
                for r in family:
                    counter["exact"].append(
                        all(ok[r["id"] + "#" + str(i)] for i in range(len(r["tasks"])))
                    )
                for left, r in combinations(family, 2):
                    tasks = list(zip(left["tasks"], r["tasks"], strict=True))
                    d = sum(a["action"] != b["action"] for a, b in tasks)
                    for i, (a, b) in enumerate(tasks):
                        require(a["q"] == b["q"], "paired task drift")
                        x, y = (v["id"] + "#" + str(i) for v in (left, r))
                        k = "switch" if a["action"] != b["action"] else "keep"
                        counter[k].append(ok[x] and ok[y])
                        counter[k + "_changed"].append(acts[x] != acts[y])
                        if d >= 2:
                            counter["multi_" + k].append(ok[x] and ok[y])
            for key, vals in counter.items():
                recorded = results["paired"][part][key]
                require(
                    (recorded["correct"][method], recorded["n"])
                    == (sum(vals), len(vals)),
                    "pair disagreement",
                )
            out[part]["methods"][method] = {
                k: dict(
                    n=len(v),
                    correct=sum(ok[i] for i in v),
                    actions=Counter(acts[i] for i in v),
                    example_error=next((i for i in v if not ok[i]), None),
                )
                for k, v in tags.items()
            }
    times = read(R / "timings.json")
    hot = 0
    for key, totals in times.items():
        for rep, stats in enumerate(totals["runs"]):
            path = R / f"timing-{key}-{rep}.json"
            require(sha(path) == stats["sha"], "raw timing")
            data = read(path)["hot"]
            hot += len(data)
            for n, info in stats["bins"].items():
                sample = sorted(t["ms"] for t in data if t["n"] == int(n))
                require(
                    info["p95"] == sample[ceil(0.95 * len(sample)) - 1], "p95 drift"
                )
    save(
        R / "audit.json",
        dict(
            code=sha(__file__),
            predictions=count,
            hot=hot,
            panels=out,
            historical_pairs=historical_pairs(pred),
        ),
    )
    print(count, hot)


if __name__ == "__main__":
    main()
