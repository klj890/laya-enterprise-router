"""Verify the December research snapshot without inference, networking or reserved inputs."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from free_dialogue_cases import cases
from sufficiency_panel import rows

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "reports/evidence"


def read(name):
    return json.loads((EVIDENCE / f"{name}-2026-12-12.json").read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(path, reference):
    require(sha256((ROOT / path).read_bytes()).hexdigest() == reference, str(path))


def verify():
    manifest = ROOT / "SHA256SUMS"
    files = set()
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            value, filename = line.split("  ", 1)
            path = Path(filename)
            require(not path.is_absolute() and ".." not in path.parts and path not in files, filename)
            require((ROOT / path).resolve().is_relative_to(ROOT), filename)
            check(path, value)
            files.add(path)
    handoff = read("research-handoff")
    for name, expected in handoff["handoff_artifacts_sha256"].items():
        check(name, expected)
    for name, item in handoff["frozen_inputs"].items():
        check(name, item["sha256"])
    require(handoff["run3"]["automatic_skip"] is False and handoff["e3"]["deployment_ready"] is False,
            "Unexpected policy status")
    require(handoff["local_api_smoke"]["routed_actions"] == ["retrieve", "clarify"], "API archive")
    comparison = read("research-comparisons")
    historical = json.loads((EVIDENCE / "research-paired-comparisons-2026-11-29.json").read_text())
    for report in (comparison, historical):
        report.pop("total_replay_seconds")
    require(comparison == historical, "Paired statistics changed")
    require(comparison["public_candidates"]["strict_counts"]["oracle"] == 81, "Candidate screen")
    panel = handoff["candidate_synthetic_panel"]
    check(panel["manifest"], panel["sha256"])
    contract = json.loads((ROOT / panel["manifest"]).read_text())
    for name, expected in contract["file_sha256"].items():
        check(Path(panel["manifest"]).parent / name, expected)
    require(not contract["training_ready"] and contract["matrix"]["recorded_slots"] == 0, "Candidate status")
    for name, script, plan, key in (
        ("short-evidence-binding", None, "short-evidence-binding", "plan_sha256"),
        ("short-binding-wording", "check_short_binding_wording", None, None),
        ("evidence-sufficiency", None, "evidence-sufficiency", "plan_sha256"),
        ("dialogue-shortcuts", "audit_dialogue_shortcuts", "shortcut-audit", "plan_sha256"),
        ("dialogue-sensitivity", "check_dialogue_sensitivity", "dialogue-sensitivity", "addendum_sha256"),
        ("matched-inputs", "check_matched_inputs", "matched-inputs", "plan_sha256"),
    ):
        obj = read(name)
        if plan:
            check(f"docs/plans/2026-12-12-{plan}.md", obj[key])
        if script:
            check(f"scripts/{script}.py", obj.get("script_sha256") or obj.get("source_sha256") or obj["code_sha256"])
        else:
            for filename, value in obj["code_sha256"].items():
                check("scripts/" + filename, value)
    training = read("train-signals")
    for filename, value in training["sha256"].items():
        check(filename, value)
    require(training["short"]["probes"]["punctuation"]["correct"] == 1200, "Surface control")
    diagnostic = read("dialogue-shortcuts")
    check("scripts/free_dialogue_cases.py", diagnostic["prompts_sha256"])
    expected_rows = list(cases())
    for row, pred in zip(expected_rows, diagnostic["predictions"], strict=True):
        require((row["id"], row["label"], row["expected_execution"]) ==
                (pred["id"], pred["gold"], pred["execution"]), "Free dialogue alignment")
    free_counts = {}
    for arm, metrics in diagnostic["metrics"].items():
        groups = defaultdict(list)
        for row, p in zip(expected_rows, diagnostic["predictions"], strict=True):
            groups[row["scenario_family_id"]].append((p["gold"], p[arm]))
        total = sum(p[arm] == p["gold"] for p in diagnostic["predictions"])
        require(total == metrics["metrics"]["correct"], arm)
        free_counts[arm] = total
        for key in ("stable", "switch"):
            selected = [g for g in groups.values() if (g[0][0] == g[1][0]) == (key == "stable")]
            expected = {"total": len(selected), "changed": sum(a[1] != b[1] for a, b in selected),
                        "both_correct": sum(all(y == p for y, p in g) for g in selected)}
            require(expected == metrics["pairs"][key], f"{arm}/{key}")
    controlled = read("evidence-sufficiency")
    items = rows()
    require(len(items) == len(set(controlled["row_order"])) == 1920, "Structured count")
    require([r["id"] for r in items] == controlled["row_order"] and
            [r["label"] for r in items] == controlled["gold"], "Structured alignment")
    structured = {}
    for report in (controlled, read("matched-inputs")):
        for arm, predictions in report["actions"].items():
            counts = Counter(r["label"] for r, p in zip(items, predictions, strict=True) if r["label"] == p)
            metrics = report["scores"][arm] if "scores" in report else report["results"][arm]["summary"]
            for label, action in (("retrieve", "retrieve"), ("skip", "direct"), ("clarify", "clarify")):
                require(metrics["by_execution"][action]["correct"] == counts[label], arm)
            require(metrics["correct"] == sum(counts.values()), arm)
            structured[arm] = sum(counts.values())
    by_id = dict(zip(controlled["row_order"], zip(controlled["gold"], controlled["actions"]["sufficient"],
                                                  strict=True), strict=True))
    complete = {}
    for size, value in controlled["long"].items():
        records = value["records"]
        for r in records:
            require(len(r["row_ids"]) == int(size) and [by_id[i] for i in r["row_ids"]]
                    == list(zip(r["gold"], r["predicted"], strict=True)), "Combination mismatch")
        complete[size] = sum(r["gold"] == r["predicted"] for r in records)
        require(len(records) == 32 and complete[size] == value["complete"], "Combination score")
    tests = read("research-regression-pinned")
    require(tests["successful"] and not tests["blocked_file_accesses"] and tests["passed"] == tests["ran"] == 313
            and tests["discovered"] == 340 and len(tests["excluded_reserved_split_tests"]) == 27, "Regression")
    return {"scope": "archived evidence and counts only", "verified_manifest_entries": len(files),
            "free_correct": free_counts, "structured_correct": structured, "complete": complete}


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
