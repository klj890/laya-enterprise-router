"""Read-only R29/R30 design arithmetic. No inference, selection or timing."""

import hashlib
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
EVIDENCE = REPORTS / "evidence"
R29 = EVIDENCE / "weight-language-2026-12-12"
R30 = EVIDENCE / "semantic-recovery-2026-12-12"
R24 = EVIDENCE / "consumer-decisions-2026-12-12"


def require(value, msg):
    if not value:
        raise ValueError(msg)


def read(path, sources, archived=True):
    data = path.read_bytes()
    key = str(path.relative_to(ROOT))
    sources[key] = hashlib.sha256(data).hexdigest()
    if archived:
        manifest = json.loads((path.parent / "manifest.json").read_text())
        require(manifest[key] == sources[key], key)
    return json.loads(data)


def repair_bound(counts, correct, thresholds):
    require(set(counts) == {2, 4, 8} and set(correct) == set(counts), "buckets")
    require(all(0 <= correct[k] <= n for k, n in counts.items()), "counts")
    target = {
        k: math.ceil(
            n
            * Fraction(
                str(thresholds[f"long_request_exact_completion_{k}_tasks"]["minimum"])
            )
        )
        for k, n in counts.items()
    }
    deficits = {k: max(0, target[k] - correct[k]) for k in counts}
    total = sum(counts.values())
    overall = math.ceil(
        total
        * Fraction(str(thresholds["long_request_exact_completion_overall"]["minimum"]))
    )
    required = max(sum(deficits.values()), overall - sum(correct.values()))
    budget = math.floor(
        total * Fraction(str(thresholds["fallback_rate_long_request"]["maximum"]))
    )
    return dict(
        counts=counts,
        correct=correct,
        target=target,
        deficits=deficits,
        required=required,
        fallback_budget=budget,
        min_first_pass_net_gain=max(0, required - budget),
    )


def summarize(records, limits):
    times = defaultdict(list)
    for indices, record in records.items():
        seconds = record["seconds"]
        require(math.isfinite(seconds) and seconds > 0, "latency")
        times[len(indices)].append(seconds)
    require(
        {k: len(v) for k, v in times.items()} == {2: 24, 4: 24, 8: 24}, "not matched"
    )
    p95 = {k: 1000 * sorted(v)[math.ceil(0.95 * len(v)) - 1] for k, v in times.items()}
    return dict(
        p95_ms=p95,
        requests_per_s=len(records) / math.fsum(r["seconds"] for r in records.values()),
        sequences=sum(sum(r["sizes"]) for r in records.values()),
        worst_budget_ratio=max(p95[k] / limits[f"long_{k}_task_p95_ms"] for k in times),
    )


def main():
    sources = {}
    protocol = read(REPORTS / "evaluation-protocol-v3.json", sources, False)
    require(protocol["status"] == "frozen", "protocol")
    labels = read(R24 / "local-labels.json", sources)
    panels = read(R30 / "results.json", sources)["panels"]
    bounds = {}
    for name in ("long", "independent"):
        meta = [r for r in labels if r["panel"] == name]
        panel = panels[name]
        require([r["id"] for r in meta] == panel["ids"], "label order")
        requests = defaultdict(list)
        require(
            len(meta) == len(panel["actions"]["W"]) == len(panel["gates"]), "row count"
        )
        for i, m in enumerate(meta):
            requests[m["request"]].append(i)
        counts = Counter(map(len, requests.values()))
        correct = {
            k: sum(
                all(panel["actions"]["W"][i] == meta[i]["gold"] for i in g)
                for g in requests.values()
                if len(g) == k
            )
            for k in counts
        }
        require(
            correct == {int(k): v for k, v in panel["metrics"]["W"]["bins"].items()},
            "score",
        )
        bounds[name] = repair_bound(counts, correct, protocol["thresholds"])
        if name == "independent":
            expected = {
                tuple(g): [[panel["actions"]["W"][i], panel["gates"][i]] for i in g]
                for g in requests.values()
            }
    timings = []
    for rep in range(2):
        arms = {}
        for arm in ("eager", "lazy"):
            run = read(R29 / f"{arm}-{rep}.json", sources)
            require(
                run["arm"] == arm and run["rep"] == rep and run["device"] == "mps",
                "schedule",
            )
            records = {tuple(r["indices"]): r for r in run["hot"]}
            require(
                len(records) == len(run["hot"])
                and {g: v["answers"] for g, v in records.items()} == expected,
                "decision or request drift",
            )
            arms[arm] = records
        require(list(arms["eager"]) == list(arms["lazy"]), "order")
        arms["size_replay_only"] = {
            g: arms["lazy" if len(g) == 8 else "eager"][g] for g in expected
        }
        timings.append(
            {a: summarize(v, protocol["latency_budgets"]) for a, v in arms.items()}
        )
    return dict(
        sources=sources,
        scope="Historical W action replay. Mixed timings are estimates only.",
        long_action_bounds=bounds,
        long_projection_timing=timings,
    )


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True))
