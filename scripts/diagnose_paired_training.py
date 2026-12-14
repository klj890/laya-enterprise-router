"""Post hoc R37 slices. Results are descriptive and cannot select or alter a head."""

from collections import defaultdict, Counter
from itertools import combinations
from r31_coverage import EV, read, sha, save, lines, require, group
from audit_history_transfer import bucket

R = EV / "r37"


def summarize(rows, pred, keys):
    families = group(rows, lambda r: r["family"])
    slices = defaultdict(list)
    for family, requests in families.items():
        for i, tasks in enumerate(zip(*(r["tasks"] for r in requests), strict=True)):
            changed = len({t["action"] for t in tasks}) > 1
            keys_here = [r["id"] + "#" + str(i) for r in requests]
            ys = [t["action"] for t in tasks]
            for n, t in enumerate(tasks):
                slices[bucket(t)].append((family, [keys_here[n]], [ys[n]]))
                if t["execution"] == "retrieve" and t["valid"] == 0:
                    slices["invalid_" + t["factor"]].append(
                        (family, [keys_here[n]], [ys[n]])
                    )
            for u, v in combinations(range(len(requests)), 2):
                if ys[u] != ys[v]:
                    continue
                affected = sum(
                    x["action"] != y["action"]
                    for x, y in zip(
                        requests[u]["tasks"], requests[v]["tasks"], strict=True
                    )
                )
                if affected >= 2:
                    label = "conditional_keep" if changed else "constant_keep"
                    pair = (family, [keys_here[u], keys_here[v]], [ys[u], ys[v]])
                    slices[label].append(pair)
                    if not changed:
                        slices["constant_" + tasks[0]["execution"]].append(pair)
    output = {}
    for name, examples in slices.items():
        scores = {}
        for k in keys:
            outcomes = Counter()
            for fam, ids, y in examples:
                correct = [a == pred[k][i] for i, a in zip(ids, y, strict=True)]
                outcomes[sum(correct)] += 1
            scores[k] = dict(correct=outcomes[len(examples[0][1])], histogram=outcomes)
        output[name] = dict(
            n=len(examples), families=len({e[0] for e in examples}), scores=scores
        )
    return output


def repair(rows, pred):
    """Give an oracle the labels in a subset, leave every other output untouched."""
    stats = Counter()
    hist = Counter()
    for r in rows:
        tasks = r["tasks"]
        stats["requests"] += 1
        stats["has_clarify"] += int(any(t["action"] == "clarify" for t in tasks))
        failures = [
            t
            for i, t in enumerate(tasks)
            if pred[r["id"] + "#" + str(i)] != t["action"]
        ]
        hist[len(failures)] += 1
        stats["exact"] += int(not failures)
        stats["wrong_clarify"] += int(any(t["action"] == "clarify" for t in failures))
        for label, allowed in (
            ("clarify", {"clarify"}),
            ("tool", {"live_tool"}),
            ("retrieve", {"retrieve"}),
            ("direct", {"direct"}),
            ("clarify_tool", {"clarify", "live_tool"}),
            ("clarify_retrieve", {"clarify", "retrieve"}),
        ):
            stats["repair_" + label] += int(
                all(t["execution"] in allowed for t in failures)
            )
    return dict(totals=stats, histogram=hist)


def main():
    p = read(R / "predictions.json")
    val = lines(R / "validation.jsonl")
    keys = list(p["methods"])
    ids = [r["id"] + "#" + str(i) for r in val for i in range(len(r["tasks"]))]
    require(ids == p["ids"][-len(ids) :], "alignment")
    pred = {
        k: dict(zip(ids, p["methods"][k]["actions"][-len(ids) :], strict=True))
        for k in keys
    }
    output = {
        k: summarize([r for r in val if (len(r["tasks"]) == 1) == short], pred, keys)
        for k, short in [("short", True), ("long", False)]
    }
    fixed = read(R / "results.json")["paired"]["R37_long"]["multi_keep"]
    groups = [
        v
        for k, v in output["long"].items()
        if k in ("conditional_keep", "constant_keep")
    ]
    require(sum(v["n"] for v in groups) == fixed["n"], "fixed count")
    for key in keys:
        require(
            sum(v["scores"][key]["correct"] for v in groups) == fixed["correct"][key],
            "fixed agreement",
        )
    save(
        R / "diagnosis.json",
        dict(
            code=sha(__file__),
            predictions=sha(R / "predictions.json"),
            panels=output,
            repair={
                n: {
                    key: repair([r for r in val if len(r["tasks"]) == n], pred[key])
                    for key in keys
                }
                for n in (2, 4, 8)
            },
        ),
    )


if __name__ == "__main__":
    main()
