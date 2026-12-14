"""Post-confirmation observational diagnostic. No data changes or model selection."""

from collections import Counter
from time import perf_counter
from r31_coverage import EV, ROOT, OUT, group, read, save, sha, require, lines
from r32_vectors import VALID, TRAIN, flatten, model, encode
from r32_quality import compare, old_rows, audit
from r35_evaluate import infer, FINAL
from r35_score import intervals
import torch

DIR = EV / "history-supplement"


def controls():
    # Compare M0 scale arms against the same readout using old training, by family.
    result = {}
    run = read(FINAL / "predictions.json")
    val = flatten(lines(VALID), "validation")
    sizes = Counter(r["request"] for r in val)
    require([r["id"] for r in val] == run["ids"][: len(val)], "alignment")
    for kind in ("short", "long"):
        selected = [
            i
            for i, r in enumerate(val)
            if (sizes[r["request"]] == 1) == (kind == "short")
        ]
        reqs = group(selected, lambda i: val[i]["request"])
        families = group(list(reqs), lambda k: val[reqs[k][0]]["family"])
        result[kind] = {}

        def good(uid, key):
            return int(
                all(run["actions"][key][i] == val[i]["action"] for i in reqs[uid])
            )

        for key in ("base", "quarter", "half", "M0", "W", "M2", "M3"):
            match = [good(uid, key) for uid in reqs]
            delta = [
                (m, m - good(uid, "base"), 1)
                for uid, m in zip(reqs, match, strict=True)
            ]
            ci = intervals([val[ix[0]] for ix in reqs.values()], delta)
            hist = Counter(
                sum(good(uid, key) for uid in family) for family in families.values()
            )
            result[kind][key] = dict(
                fully_correct_requests=sum(match),
                delta_to_base=ci["delta_to_W"],
                correct_requests_per_family=hist,
                correct_families=hist[6 if kind == "short" else 3],
            )
    return result


def main():
    torch.set_num_threads(2)
    lock = read(FINAL / "lock.json")
    require(
        all(sha(ROOT / k) == v for k, v in lock["files"].items()),
        "original lock changed",
    )
    p = DIR / "requests.jsonl"
    requests = lines(p)
    subset, summary = audit(requests, "validation")
    require(len(subset) == 72 and summary["families"] == 12, "expected scope")
    groups = group(range(len(subset)), lambda i: subset[i]["family"])
    require(
        all(
            len(v) == 6
            and len({subset[i]["q"] for i in v}) == 1
            and len({requests[i]["condition"] for i in v}) == 6
            for v in groups.values()
        ),
        "not counterfactual",
    )
    matches = compare(
        old_rows()
        + flatten(lines(TRAIN), "train")
        + flatten(lines(VALID), "validation")
        + [r for v in read(OUT / "development.json").values() for r in v],
        subset,
    )
    require(
        not matches["identical_pairs"]
        and not matches["near_ge_08"]
        and not matches["common_families"],
        "duplicate",
    )
    require(not (DIR / "supplement.json").exists(), "already scored")
    t = perf_counter()
    agent = model()
    t1 = perf_counter()
    x, meta = encode(agent, subset)
    t2 = perf_counter()
    out = infer(subset, x, {})
    stats = {}
    gold = [r["action"] for r in subset]
    mask = group(range(len(subset)), lambda i: requests[i]["condition"])
    for arm, choices in out["actions"].items():
        hit = [y == a for y, a in zip(gold, choices)]
        totals = Counter()
        for ix in groups.values():
            effective = next(i for i in ix if requests[i]["condition"] == "effective")
            for i in ix:
                if i == effective:
                    continue
                key = "switch" if gold[i] != gold[effective] else "keep"
                totals[key] += 1
                totals[key + "_both"] += int(hit[i] and hit[effective])
                totals[key + "_changed"] += int(choices[i] != choices[effective])
        stats[arm] = dict(
            correct=sum(hit),
            families=sum(all(hit[i] for i in ix) for ix in groups.values()),
            relative_to_effective=totals,
            by_condition={k: sum(hit[i] for i in ix) for k, ix in mask.items()},
        )
    save(
        DIR / "supplement.json",
        dict(
            data=sha(p),
            code=sha(__file__),
            original_lock=sha(FINAL / "lock.json"),
            precheck=summary,
            overlap=matches,
            load_s=t1 - t,
            encoding_s=t2 - t1,
            encoding=meta,
            stats=stats,
            predictions=out,
        ),
    )
    print(stats["W"], stats["M0"])


if __name__ == "__main__":
    save(FINAL / "paired-scale.json", controls())
    main()
