"""R24 paired comparisons on already registered development inputs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from audit_consumer_decisions import audit, decision
from audit_research_comparisons import group_interval
from consumer_panel import SIZES
from run_consumer_decisions import LABELS, require, sha
from replay_context_studies import write


def load(path):
    return json.loads(path.read_text())


def verified(root, name):
    directory = root / name
    report = audit(directory)
    require(report == load(root / (name + "-audit.json")), "Stored audit mismatch")
    run = load(directory / "run.json")
    require(run["model"] == name.split("-")[0] and run["device"] == ("mps" if "-mps" in name else "cuda"),
            "Wrong device or model")
    require(run["code"] == sha(Path(__file__).with_name("run_consumer_decisions.py")), "Runner drift")
    return [json.loads(line) for line in (directory / "predictions.jsonl").read_text().splitlines()]


def stability(a, b):
    pairs = list(zip(a, b, strict=True))
    diffs = [abs(x-y) for l, r in pairs if "p" in l and "p" in r
             for x, y in zip(l["p"], r["p"], strict=True)]
    return dict(n=len(pairs), changed=sum(decision(l) != decision(r) for l, r in pairs),
                changed_p=sum(l.get("p") != r.get("p") for l, r in pairs),
                max_abs_diff=max(diffs, default=None))


def contrast(rows):
    families, a, b = zip(*rows, strict=True)
    differences = [int(y)-int(x) for x, y in zip(a, b, strict=True)]
    return dict(total=len(rows), before=sum(a), after=sum(b),
                gained=differences.count(1), lost=differences.count(-1),
                interval=group_interval(families, differences, bounded=False))


def paired(metadata, a, b):
    panels = {}
    for key in SIZES:
        rows = [(m, decision(x), decision(y)) for m, x, y in zip(metadata, a, b, strict=True)
                if m["panel"] == key]
        panels[key] = dict(correct=contrast([(m["family"], x == m["gold"], y == m["gold"])
                                             for m, x, y in rows]))
        if key == "short":
            panels[key]["false_retrieve"] = contrast([(m["family"], x == "retrieve", y == "retrieve")
                                                       for m, x, y in rows if m["gold"] != "retrieve"])
        if key in ("long", "independent", "direct"):
            requests = defaultdict(list)
            for m, x, y in rows:
                requests[m["request"]].append((m["family"], x == m["gold"], y == m["gold"]))
            whole = []
            for group in requests.values():
                families, hits_a, hits_b = zip(*group, strict=True)
                require(len(set(families)) == 1, "Mixed request families")
                whole.append((families[0], all(hits_a), all(hits_b)))
            panels[key]["whole"] = contrast(whole)
    return panels


def histories(metadata, inputs, predictions):
    triples = defaultdict(list)
    for m, i, r in zip(metadata, inputs, predictions, strict=True):
        if m["panel"] == "binding":
            history = json.dumps(json.loads(i["state"])[:-1], sort_keys=True)
            triples[history].append((m["gold"], decision(r)))
    require(len(triples) == 128 and all(len(v) == 3 and {g for g, _ in v} == set(LABELS)
                                        for v in triples.values()), "Binding triple drift")
    return dict(total=len(triples), correct=sum(all(g == a for g, a in v) for v in triples.values()),
                changed=sum(len({a for _, a in v} - {"missing"}) > 1 for v in triples.values()))


def compare(root):
    meta, inputs = load(root/"local-labels.json"), load(root/"inputs.json")
    result = dict(repeats={}, triples={}, pairs={})
    runs = {}
    for name in ("laya-mps", "laya-l4", "kev-l4", "flash-l4"):
        runs[name] = a = verified(root, name)
        b = verified(root, name+"-repeat")
        result["repeats"][name] = stability(a, b)
        result["triples"][name] = histories(meta, inputs, a)
    result["mps_to_cuda"] = stability(runs["laya-mps"], runs["laya-l4"])
    for left, right in (("laya", "kev"), ("laya", "flash"), ("kev", "flash")):
        result["pairs"][f"{left}_to_{right}"] = paired(meta, runs[left+"-l4"], runs[right+"-l4"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write(args.output, compare(args.root))
