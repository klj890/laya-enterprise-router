"""Post-lock evidence integrity and task-level route comparison. Never fits a model."""

import json
from collections import Counter
from r31_coverage import ROOT, EV, sha, read, save, require, lines, group, OUT, LABELS
from r32_vectors import VALID, flatten
from r34_summary import DIR, FINAL, report
from r32_public import FILE


def timed_actions(rows, outputs, directory, arms, model):
    expected = {}
    eligible = {}
    for i, r in enumerate(rows):
        if r["source"] not in ("short", "long", "independent", "validation"):
            continue
        expected.setdefault(r["request"], []).append(outputs["actions"][model][i])
        eligible.setdefault(r["request"], []).append(r)
    checks = {}
    for arm in arms:
        observations = []
        for j in range(3):
            x = read(directory / f"{arm}-{j}.json")
            records = {r["id"]: r for r in x["hot"]}
            require(set(records) == set(expected), "timing scope")
            mismatches = []
            predicted = {}
            for uid, g in eligible.items():
                r = records[uid]
                observed = [z[0] for z in r["actions"]]
                if observed != expected[uid]:
                    mismatches.append(uid)
                if len(g) != len(observed) or r["reason"]:
                    observed = ["unsupported"] * len(g)
                predicted[uid] = observed
            checks_by_bucket = {}
            for n in (1, 2, 4, 8):
                u = [k for k, g in eligible.items() if len(g) == n]
                checks_by_bucket[n] = dict(
                    n=len(u),
                    correct=sum(
                        predicted[k] == [t["action"] for t in eligible[k]] for k in u
                    ),
                    unfinished=sum("unsupported" in predicted[k] for k in u),
                    projection_difference=sum(not records[k]["aligned"] for k in u),
                )
            observations.append(dict(drift=mismatches, results=checks_by_bucket))
        checks[arm] = observations
    return checks


def gate(dev, key):
    z = {k: dev[k][key] for k in ["short", "long", "independent", "free", "binding"]}
    counts = {k: t["requests"]["overall"]["correct"] for k, t in z.items()}
    wc = {k: dev[k]["W"]["requests"]["overall"]["correct"] for k in z}
    return dict(
        both_long=all(counts[k] >= wc[k] for k in ("long", "independent"))
        and any(counts[k] > wc[k] for k in ("long", "independent")),
        short=counts["short"] >= wc["short"],
        switch=z["free"]["pairs"].get("switch_both", 0)
        > dev["free"]["W"]["pairs"].get("switch_both", 0),
        preserve=z["free"]["pairs"].get("keep_both", 0) >= 4,
        fixed=z["independent"]["fixed"][0] >= 259,
        no_added_missed_retrieval=all(
            t["confusion"]["retrieve"]["skip"]
            <= dev[k]["W"]["confusion"]["retrieve"]["skip"]
            for k, t in z.items()
        ),
    )


def frontier(dev):
    entries = {}
    for k in ("M", "W"):
        arm = "W" if k == "W" else "M0"
        scores = {p: d[arm] for p, d in dev.items()}
        for schedule, item in read(DIR / (k + ".json")).items():
            v = [
                scores[p]["requests"]["overall"]["correct"]
                for p in ["short", "free", "binding", "long", "independent"]
            ]
            v.extend(
                scores[p]["requests"][str(n)]["correct"]
                for p in ("long", "independent")
                for n in (2, 4, 8)
            )
            v.extend(
                [
                    scores["free"]["pairs"].get("switch_both", 0),
                    scores["free"]["pairs"].get("keep_both", 0),
                    scores["independent"]["fixed"][0],
                ]
            )
            tails = [max(item["p95"][str(n)]) for n in (1, 2, 4, 8)]
            entries[schedule] = dict(
                arm=arm,
                quality=v,
                worst=tails,
                qualified=all(gate(dev, arm).values())
                and item["rho"] <= 1
                and not item["drift"],
            )

    def dominates(a, b):
        x = a["quality"] + [-t for t in a["worst"]]
        y = b["quality"] + [-t for t in b["worst"]]
        return x != y and all(i >= j for i, j in zip(x, y, strict=True))

    for k, v in entries.items():
        v["dominated_by"] = [
            n
            for n, w in entries.items()
            if (n == "route") == (k == "route") and dominates(w, v)
        ]
    return entries


def replay():
    lock = read(FINAL / "lock.json")
    require(
        all(sha(ROOT / k) == v for k, v in lock["files"].items()),
        "configuration or data changed",
    )
    require(sha(FILE) == lock["public"], "public drift")
    old = read(OUT / "development.json")
    dev = [r for k, v in old.items() if k != "direct" for r in v]
    sources = read(EV / "r33-models/extended-predictions.json")
    require(sources["ids"] == [r["id"] for r in dev], "old row order")
    ds = read(EV / "r33-models/extended-development.json")
    val = flatten(lines(VALID), "validation")
    all_rows = val + flatten(lines(FILE), "external")
    run = read(FINAL / "predictions.json")
    require(
        run["ids"] == [r["id"] for r in all_rows]
        and run["locked"] == sha(FINAL / "lock.json"),
        "verification order",
    )
    results = read(FINAL / "results.json")
    sizes = Counter(r["request"] for r in val)
    panels = group(
        range(len(all_rows)),
        lambda i: ("new_short" if sizes[all_rows[i]["request"]] == 1 else "new_long")
        if i < len(val)
        else all_rows[i]["domain"],
    )
    for name, ix in panels.items():
        target = [all_rows[i]["action"] for i in ix]
        idx = group(ix, lambda i: all_rows[i]["request"])
        for arm, act in run["actions"].items():
            stat = results[name][arm]
            require(
                stat["correct"]
                == sum(act[i] == y for i, y in zip(ix, target, strict=True)),
                "accuracy",
            )
            require(
                stat["requests"]["overall"]["correct"]
                == sum(
                    all(act[i] == all_rows[i]["action"] for i in v)
                    for v in idx.values()
                ),
                "exact",
            )
            if arm in run["scores"]:
                require(
                    all(
                        act[i]
                        == LABELS[max(range(3), key=run["scores"][arm][i].__getitem__)]
                        for i in ix
                    ),
                    "probability mismatch",
                )
    for p in ("W", "M", "final"):
        directory = FINAL if p == "final" else DIR
        summary = read(directory / ("timings.json" if p == "final" else p + ".json"))
        actual = report("validation" if p == "final" else "dev", list(summary))
        require(json.loads(json.dumps(actual)) == summary, "timing mismatch")
    checks = {
        **timed_actions(dev, sources, DIR, ["eager", "lazy", "hybrid"], "W"),
        **timed_actions(
            dev, sources, DIR, ["double", "reuse", "bucket", "route"], "M0"
        ),
    }
    confirm = timed_actions(val, run, FINAL, ["reuse", "route"], "M0")
    # Use the agreement set only to describe variation. No case-level label-dependent selection.
    attribution = {}
    for p, ix in panels.items():
        delta = {}
        for a in ("W", "base", "quarter", "half", "M2", "M3"):
            pairs = Counter()
            for i in ix:
                r = all_rows[i]
                key = (
                    run["actions"][a][i] == r["action"],
                    run["actions"]["M0"][i] == r["action"],
                )
                pairs[
                    "both"
                    if all(key)
                    else "gain"
                    if key[1]
                    else "loss"
                    if key[0]
                    else "neither"
                ] += 1
            delta[a] = pairs
        attribution[p] = delta
    save(
        FINAL / "audit.json",
        dict(
            lock=sha(FINAL / "lock.json"),
            actions_checked=len(all_rows) * len(run["actions"]),
            dev=checks,
            validation=confirm,
            attribution=attribution,
            quality_gates={k: gate(ds, k) for k in ds["short"]},
            frontier=frontier(ds),
        ),
    )


if __name__ == "__main__":
    replay()
