"""Check selected equations independently and replay archived development decisions, without weights."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re

import numpy as np
import torch

from audit_context_record import check, read, recount
from audit_long_studies import deltas, verify
from enterprise_router.factorized import factorized_probabilities, request_factorized_losses, request_joint_nll
from enterprise_router.protocol import wilson_interval
from enterprise_router.train import request_weighted_nll
from independent_long_development import build_requests
from replay_context_studies import ROOT, EVIDENCE, compare, digest, write
from validate_frozen_encoder import fit_readout
from validate_joint_supervision import fit_joint
from validate_task_evidence_mask import fit_relevance_scores

METHODS = ROOT / "reports/mathematical-methods.md"


def formulas():
    blocks = re.findall(r"^\$\$\n(.*?)\n\$\$$", METHODS.read_text(), re.M | re.S)
    tags = [re.findall(r"\\tag\{(F\d\d[a-z]?)\}", block) for block in blocks]
    check(all(len(t) == 1 for t in tags), "Each display needs one tag")
    names = [t[0] for t in tags]
    expected = [f"F{i:02d}{s}" for i in range(1, 34) for s in ("ab" if i in (6, 11, 16, 27) else [""])]
    check(names == expected, "Missing or duplicated equation tag")
    tex = "% UTF-8. Include in a XeLaTeX document with ctex and amsmath, amssymb.\n"
    for block, tag in zip(blocks, names, strict=True):
        tex += "\\begin{equation}\n" + block + "\n\\label{laya:" + tag + "}\n\\end{equation}\n\n"
    return names, tex


def algebra():
    # Numerical fixtures only. No text, corpus membership or learning signal for any experiment.
    u, v = np.array([.8, .3, .6]), np.array([.75, .4, .5])
    logits = [torch.tensor(np.log(p / (1 - p))) for p in (u, v)]
    rows = [dict(request_id=r, label=y, task_clear=y != "clarify",
                 requires_enterprise_knowledge=y == "retrieve")
            for r, y in zip("abb", ("clarify", "retrieve", "clarify"))]
    probs = np.column_stack([u*v, u*(1-v), 1-u])
    np.testing.assert_allclose(factorized_probabilities(*logits).numpy(), probs, atol=1e-14, rtol=0)
    train = [-math.log(.2), -math.log(.3*.4)/2 - math.log(.4)]
    val = (-math.log(.2) - math.log(.3*.4*.4)/2)/2
    np.testing.assert_allclose(request_factorized_losses(*logits, rows).numpy(), train, atol=1e-14, rtol=0)
    np.testing.assert_allclose([float(request_joint_nll(*logits, rows)),
                                request_weighted_nll(torch.tensor(np.log(probs)), rows)], val, atol=1e-14, rtol=0)

    # Include the intercept explicitly, leave it unpenalized, solve the augmented system by least squares.
    x = np.array([[1., 0., -1.], [1., 2., 0.], [0., 1., 1.], [-1., 2., 1.], [2., 1., -1.]])
    a = np.column_stack([x, np.ones(len(x))])
    y = np.eye(3)[[0, 1, 1, 0, 2]]
    rows = [dict(request_id=r, label=k) for r, k in zip("abbcc", ("retrieve", "skip", "skip", "retrieve", "clarify"))]
    weights = np.array([2, 1, 1, 1, 1])/6
    pair = np.array([[-1, 1, 0, 0, 0], [0, 0, -1, 1, 0]])
    cross = np.array([[1, -1, -1, 1, 0]])/2
    stable = np.array([[0, -1, 1, 0, 0]])
    test = np.vstack([a, [0., 0., 0., 1.]])
    errors = {}

    def verify_fit(key, predict, target, weights, *contrasts):
        scale = np.vstack([np.diag(np.sqrt(weights)), *(d*math.sqrt(.05/len(d)) for d in contrasts)])
        design = np.vstack([scale @ a, math.sqrt(.001) * np.eye(3, 4)])
        response = np.vstack([scale @ target, np.zeros((3, target.shape[1]))])
        expected = test @ np.linalg.lstsq(design, response, rcond=None)[0]
        actual = predict(test[:, :-1]).reshape(expected.shape)
        np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=0)
        errors[key] = float(np.abs(actual-expected).max())

    pairs = [(0, 1), (2, 3)]
    verify_fit("F09-F10", fit_readout(x, rows), y, weights)
    verify_fit("F14-F15", fit_joint(x, rows, pairs, [(0, 1, 2, 3)]), y, weights, pair, cross)
    verify_fit("F16", fit_readout(x, rows, pairs=pairs, pair_weight=.05, stable_pairs=[(1, 2)],
                                  stable_weight=.05), y, weights, pair, stable)
    binary = np.array([1, -1, -1, 1, -1])
    verify_fit("F18", fit_relevance_scores(x, binary > 0), binary[:, None], np.array([3, 2, 2, 3, 2])/12)
    # Independent score-test inversion at the two Wilson endpoints.
    w = wilson_interval(19, 80)
    for endpoint in (w["lower"], w["upper"]):
        z = abs(19/80 - endpoint) / math.sqrt(endpoint * (1-endpoint)/80)
        check(abs(z-1.959963984540054) < 1e-12, "Wilson inversion failed")
    return dict(fixture_only=True, F01_F04=dict(probabilities=probs.tolist(), train_by_request=train,
                                               validation_nll=val), max_abs_error=errors, F27a=w)


def select():
    s = read(EVIDENCE / "evidence-sufficiency-2026-12-12.json")["threshold_selection"]
    positive, negative = np.asarray(s["scores"]).T
    cuts = np.arange(101)/100
    tp, fp = [(col[:, None] >= cuts).sum(axis=0) for col in (positive, negative)]
    feasible = np.flatnonzero(fp <= len(negative)*.05)
    best = max(feasible, key=lambda i: (tp[i], i))
    result = dict(threshold=float(cuts[best]), true_positive=int(tp[best]),
                  false_positive=int(fp[best]), pairs=len(positive))
    check(all(s[k] == v for k, v in result.items()), "F11 grid disagreement")
    return result


def verify_decisions(ref, result, routing=None):
    margins = result["gate_margins" if routing is not None else "margins"]
    uses = result["use_mask"] if routing is not None else ref["use_mask"]
    check(all(map(math.isfinite, margins)), "Nonfinite margin")
    if routing is not None:
        check(len(routing) == len(uses) and result["used"] == sum(uses), "Use count drift")
    new = Counter()
    for i, (old, row, margin, used) in enumerate(zip(ref["predictions"], result["predictions"],
                                                    margins, uses, strict=True)):
        expected = old["final_action"]
        if routing is not None:
            r = routing[i]
            check(r["id"] == old["id"], "History ID drift")
            check(used == (margin >= 0 and r["background"] is not None), "F20 gate mismatch")
            if used:
                expected = r["background"]
        elif not used and margin >= 0:
            expected = "clarify"
        check(row == dict(old, final_action=expected), "Prediction or reference drift")
        if old["final_action"] != expected:
            new[row["gold_action"]] += 1
    if routing is None:
        check(result["newly_clarified"] == dict(new) and result["history_unchanged"] == sum(uses),
              "F21 accounting mismatch")


def summarize(ref, score, field):
    counts = recount(score)
    changes = deltas(ref, score)
    check({k: len(v) for k, v in changes.items()} == score[field], "Paired count drift")
    for level, prefix in (("correct", ""), ("whole", "request_")):
        if level == "whole":
            if level not in score:
                continue
            buckets = counts["whole_requests"]
            check(score[level] == {k: sum(b[k] for b in buckets.values()) for k in ("correct", "total")},
                  "Whole request mismatch")
            delta = score[level]["correct"] - ref[level]["correct"]
        else:
            delta = score[level] - ref[level]
        gains, losses = ("gained", "lost") if not prefix else ("request_gains", "request_losses")
        check(delta == len(changes[gains]) - len(changes[losses]), "F26 mismatch")
    return dict(counts=counts, changes=changes)


def sensitivity(cases):
    fields = ("dependency", "tenant", "record", "subject")
    values, counts = {}, defaultdict(lambda: defaultdict(Counter))
    for row in cases:
        match = re.fullmatch(r"(仅在上一项成功完成后，)?(沿用背景材料指定的同一租户，)?"
                             r"([^，]+?)记录要求汇总(.+?)，但没有提供查询的起止时间。", row["text"])
        check(match, "Unrecognized clarification structure")
        key = match.groups(default="absent")
        flag = int(row["final_action"] == "clarify")
        old = values.setdefault(key, (flag, row["margin"]))
        check(flag == old[0] and abs(row["margin"] - old[1]) <= 1e-6, "Duplicate disagreement")
        for name, category in zip(fields, key):
            counts[name][category].update(total=1, clarified=flag)
    stats = {}
    for j, field in enumerate(fields):
        groups = defaultdict(list)
        for key, (flag, _) in values.items():
            groups[key[:j] + key[j+1:]].append(flag)
        matched = [(len(v), sum(v)) for v in groups.values() if len(v) >= 2]
        stats[field] = dict(singletons=len(groups)-len(matched), groups=len(matched),
                            varying_groups=sum(0 < c < n for n, c in matched),
                            pairs=sum(math.comb(n, 2) for n, c in matched),
                            different=sum(c*(n-c) for n, c in matched))
    return dict(unique=len(values), by_field=counts, matched=stats)


def breakdown(score, rows, losses=None):
    by_id = {r["id"] + ":" + t["subtask_id"]: (r, t, i)
             for r in rows for i, t in enumerate(r["subtasks"])}
    check(set(by_id) == {p["id"] for p in score["predictions"]}, "Input scope drift")
    domains, subjects, cases = defaultdict(Counter), defaultdict(Counter), []
    for p, margin in zip(score["predictions"], score["margins"], strict=True):
        row, t, i = by_id[p["id"]]
        check(row["split"] == "validation" and t["gold_action"] == p["gold_action"], "Reference drift")
        if "focus_position" in row:
            if p["id"] not in losses:
                continue
            check(p["final_action"] == "clarify" and p["gold_action"] != "clarify", "Unexpected loss")
            subject = t["text"]
        elif p["gold_action"] == "clarify":
            subject = re.search(r"记录要求汇总(.+?)，但", t["text"]).group(1)
        else:
            continue
        for group in [domains[row["domain"]], subjects[subject]]:
            group["total"] += 1
            group["clarified"] += int(p["final_action"] == "clarify")
        cases.append(dict(**p, margin=margin, text=t["text"], family=row["scenario_family_id"],
                          focus=(i == row["focus_position"]) if "focus_position" in row else None))
    return dict(domains=domains, subjects=subjects, cases=cases)

def audit():
    tags, tex = formulas()
    check((METHODS.with_suffix(".tex")).read_text() == tex, "TeX export drift")
    numerical = algebra()
    prior, prior_log = verify("context-dispatch", "")
    inventory = EVIDENCE / "missing-inventory-2026-12-12.json"
    check(digest(inventory) == digest(inventory.with_stem(inventory.stem + "-repeat")), "Inventory mismatch")
    info = read(inventory)
    check(info["code_sha256"] == digest(ROOT / "scripts/audit_missing_arguments.py"), "Inventory drift")
    studies, logs, replays = {}, {}, {}
    for name in ("evidence-gate", "missing-arguments"):
        studies[name], logs[name] = verify(name, "")
        replay, log = verify(name, "-repeat")
        replays[name] = dict(rows=compare(studies[name], replay), original=logs[name]["result_sha256"],
                             repeat=log["result_sha256"])
    gate, missing = studies.values()
    check(gate["prior_sha256"] == prior_log["result_sha256"] and
          missing["prior_sha256"] == logs["evidence-gate"]["result_sha256"] and
          info["plan_sha256"] == missing["plan_sha256"] and
          missing["inventory_sha256"] == digest(inventory), "Source lineage drift")
    check(gate["archive_sha256"] == digest(EVIDENCE / "crossed-evidence-relevance-development-2026-11-29.json"),
          "Archived crossed panel drift")
    g, m = gate["results"], missing["results"]
    ledger = {"R11_vs_task": defaultdict(dict), "R12_vs_base": defaultdict(dict)}
    for arm, panels in g.items():
        for k, score in panels.items():
            verify_decisions(prior["results"]["ridge"][k], score, prior["routing"][k])
            if arm in ("both", "task_cos"):
                other = "expanded" if arm == "both" else "cos_crossed"
                check(score["gate_margins"] == list(map(min, g["task"][k]["gate_margins"],
                                                       g[other][k]["gate_margins"])), "F20 intersection drift")
            if arm == "task":
                check(score["predictions"] == prior["results"]["ridge_history"][k]["predictions"] and
                      score["use_mask"] == [r["used"] for r in prior["routing"][k]], "R10 drift")
            ledger["R11_vs_task"][arm][k] = summarize(g["task"][k], score, "vs_task")
    for k, base in m["base"].items():
        ref = g["both"][k] if k != "coverage" else dict(prior["results"]["ridge"][k],
                                                       use_mask=[False] * base["total"])
        check(base == ref, "R12 baseline drift")
        recount(base)
        for arm in ("A", "B", "C", "D", "E"):
            score = m[arm][k]
            verify_decisions(base, score)
            ledger["R12_vs_base"][arm][k] = summarize(base, score, "vs_base")
    long_path = ROOT / "data-v3-long/validation.jsonl"
    long_rows = [json.loads(line) for line in long_path.read_text().splitlines()]
    losses = ledger["R12_vs_base"]["C"]["independent"]["changes"]["lost"]
    independent = breakdown(m["C"]["independent"], build_requests(), losses)
    check(len(independent["cases"]) == len(losses), "Wrong intervention scope")
    original = breakdown(m["C"]["long"], long_rows)
    return dict(scope="Selected numeric checks and full stored prediction replay. No evaluation on reserved data.",
                script_sha256=digest(Path(__file__)), equation_tags=tags, methods_sha256=digest(METHODS),
                tex_sha256=digest(METHODS.with_suffix(".tex")), numerical=numerical, F11=select(),
                F19_archived_only=gate["cosine_training"], inventory_sha256=digest(inventory), replays=replays,
                ledger=ledger, validation_sha256=digest(long_path),
                sensitivity_plan_sha256=digest(ROOT / "docs/plans/2026-12-12-missing-sensitivity.md"),
                posthoc_C=dict(original_clarify=original, F33=sensitivity(original["cases"]),
                               independent_new_errors=independent))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit()
    write(args.output, result)
    print("Replayed", {k: v["rows"] for k, v in result["replays"].items()})
    print("Maximum absolute errors", result["numerical"]["max_abs_error"])
