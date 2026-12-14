"""Read-only recalculation from frozen predictions, never performs inference."""

from collections import Counter, defaultdict
from math import ceil
from r31_coverage import ROOT, EV, LABELS, read, require, sha, save


def audit(n):
    root = EV / f"r{n}"
    for file, h in read(root / "lock.json")["files"].items():
        if not file.startswith("checkpoints/"):
            require(sha(ROOT / file) == h, file)
    inputs = read(root / "requests.json")
    run = read(root / "predictions.json")
    results = read(root / "results.json")
    require(
        results["predictions"] == sha(root / "predictions.json")
        and run["lock"] == sha(root / "lock.json"),
        "lock",
    )
    if n > 38:
        for k in (1, 2, 4, 8):
            atoms = Counter(
                (t["q"], t["action"], t["h"])
                for r in inputs
                if len(r["tasks"]) == k
                for t in r["tasks"]
            )
            if k == 1:
                base = atoms
            require(base == atoms and len(atoms) == 256, "matched items")
    total = 0
    errors = {}
    for key, rec in run["methods"].items():
        pos = 0
        counts = defaultdict(Counter)
        hist = Counter()
        for r in inputs:
            width = len(r["tasks"])
            if "rev" in key and width != 8:
                continue
            group = ("short" if width == 1 else "long") if n == 38 else str(width)
            c = counts[group]
            wrong = 0
            for t in r["tasks"]:
                a = rec["actions"][pos]
                p = rec["prob"][pos]
                require(
                    a == LABELS[p.index(max(p))] and abs(sum(p) - 1) < 2e-7,
                    "probabilities",
                )
                wrong += int(a != t["action"])
                c["item"] += int(a == t["action"])
                c["execution_clarify"] += int(a == t["action"] == "clarify")
                c["retrieve_skip"] += int(t["action"] == "retrieve" and a == "skip")
                pos += 1
            c["exact"] += int(wrong == 0)
            if width == 8:
                hist[wrong] += 1
        require(pos == len(rec["actions"]) == len(rec["prob"]), "count")
        total += pos
        errors[key] = hist
        for group, c in counts.items():
            for name, value in c.items():
                stats = results["panels"][group]["metrics"]
                if name in stats:
                    require(stats[name]["events"][key] == value, (group, key, name))
    hot = 0
    for arm, runs in results["timings"].items():
        for rep, summary in enumerate(runs):
            path = root / f"timing-{arm}-{rep}.json"
            require(sha(path) == summary["sha"], "timing sha")
            raw = read(path)["hot"]
            hot += len(raw)
            for k, b in summary["bins"].items():
                times = sorted(t["ms"] for t in raw if t["n"] == int(k))
                require(
                    len(times) == b["n"]
                    and times[ceil(0.95 * len(times)) - 1] == b["p95"],
                    "p95",
                )
    presence = defaultdict(Counter)
    for r in inputs:
        if len(r["tasks"]) == 8:
            for t in r["tasks"]:
                presence[str(bool(t["h"]))][t["action"]] += 1
    return dict(
        results=sha(root / "results.json"),
        predictions=total,
        hot=hot,
        errors_per_eight=errors,
        presence=presence,
        presence_only_correct_ceiling=sum(max(c.values()) for c in presence.values()),
    )


if __name__ == "__main__":
    save(
        EV / "r38-r40-audit.json",
        dict(code=sha(__file__), rounds={n: audit(n) for n in (38, 39, 40)}),
    )
