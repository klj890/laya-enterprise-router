"""Pre-fit hygiene. Validation input comparisons emit only counts, no predictions or labels."""

from r31_coverage import (
    read,
    save,
    sha,
    lines,
    OUT,
    coverage,
    group,
    require,
    LABELS,
    norm,
)
from r32_vectors import CONTROL, TRAIN, VALID, flatten, old_rows
from collections import Counter, defaultdict


def linked(rows):
    parents = {r["family"]: r["family"] for r in rows}

    def root(f):
        while parents[f] != f:
            parents[f] = parents[parents[f]]
            f = parents[f]
        return f

    seen = {}
    for r in rows:
        keys = [("input", norm(r["q"]), norm(r["h"])), ("request", r["request"])]
        for k in ("conversation", "version_chain", "rule"):
            if r.get(k):
                keys.append((k, r[k]))
        for key in keys:
            f = root(r["family"])
            u = root(seen.setdefault(key, f))
            parents[max(f, u)] = min(f, u)
    return {k: root(k) for k in parents}


def audit(reqs, split):
    seen = set()
    for r in reqs:
        require(
            r["split"] == split
            and r["family"].startswith(split)
            and len(r["tasks"]) in (1, 2, 4, 8),
            "schema",
        )
        key = norm(r["history"]), tuple(norm(t["q"]) for t in r["tasks"])
        require(
            key not in seen and key[1] and all(key[1]), "duplicate or empty request"
        )
        seen.add(key)
        for t in r["tasks"]:
            a = t["action"]
            require(
                a in LABELS
                and t["execution"]
                in (("live_tool", "direct") if a == "skip" else (a,)),
                "execution",
            )
            require(
                len(t["aux"]) == 5 and all(v in (0, 1, None) for v in t["aux"]), "aux"
            )
            require(
                t["reason"]
                and all(k in t for k in ("object", "required", "as_of", "evidence")),
                "annotation",
            )
    require(len({r["id"] for r in reqs}) == len(reqs), "duplicate id")
    sizes = Counter(len(r["tasks"]) for r in reqs)
    flat = flatten(reqs, split)
    by = group(flat, lambda r: (norm(r["q"]), norm(r["h"])))
    conflicts = [v for v in by.values() if len({r["action"] for r in v}) > 1]
    return flat, dict(
        requests=len(reqs),
        actions=len(flat),
        sizes=sizes,
        families=len({r["family"] for r in reqs}),
        normalized_pairs=len(by),
        conflicting_inputs=len(conflicts),
        components=len(set(linked(flat).values())),
    )


def compare(left, right):
    def pair(r):
        return norm(r["q"]), norm(r["h"])

    def grams(x):
        return {x[i : i + 4] for i in range(len(x) - 3)}

    keys = set(map(pair, left))
    index = defaultdict(list)
    for i, (q, h) in enumerate(sorted(keys)):
        g = grams(q + "#" + h)
        for a in g:
            index[a].append((i, len(g)))
    near = 0
    peak = 0
    for q, h in set(map(pair, right)):
        t = grams(q + "#" + h)
        counts = Counter(k for a in t for k in index.get(a, ()))
        top = max((n / (len(t) + m - n) for (_, m), n in counts.items()), default=0)
        peak = max(top, peak)
        near += top >= 0.8
    return dict(
        identical_pairs=len(keys.intersection(map(pair, right))),
        common_queries=len({q for q, h in keys} & {norm(r["q"]) for r in right}),
        common_histories=len({h for q, h in keys if h} & {norm(r["h"]) for r in right}),
        near_ge_08=near,
        maximum_jaccard=peak,
        common_families=len({r["family"] for r in left} & {r["family"] for r in right}),
    )


def main():
    pilot = lines(TRAIN.with_name("pilot.jsonl"))
    reqs = lines(TRAIN)
    training, ts = audit(reqs, "train")
    valid, vs = audit(lines(VALID), "validation")
    ref = {r["id"]: r for r in reqs}
    changes = [r["id"] for r in pilot if ref[r["id"]] != r]
    by = read(OUT / "development.json")
    dev = [r for rows in by.values() for r in rows]
    old = old_rows()
    require(
        not set(r["request"] for r in training + old)
        & set(r["request"] for r in valid),
        "request ID",
    )
    matches = {
        k: compare(a, b)
        for k, a, b in [
            ("old_new", old, training),
            ("train_dev", training, dev),
            ("train_language", training, by["language"]),
            ("train_validation", old + training, valid),
            ("dev_validation", dev, valid),
        ]
    }
    info = dict(
        sha={
            p.name + str(p.parent.name): sha(p)
            for p in [TRAIN, VALID, TRAIN.with_name("pilot.jsonl")]
        },
        code=sha(__file__),
        pilot_changes=changes,
        train=ts,
        validation=vs,
        matches=matches,
        training_inventory=coverage(training),
    )
    save(CONTROL / "quality.json", info)
    print(ts, vs, matches, "pilot changes", len(changes))
    require(
        not ts["conflicting_inputs"] and not vs["conflicting_inputs"],
        "conflicting actions",
    )
    for name, record in matches.items():
        require(not record["identical_pairs"] and not record["common_families"], name)


if __name__ == "__main__":
    main()
