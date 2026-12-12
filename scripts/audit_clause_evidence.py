"""Recount full predictions and deletion margins without assigning labels to incomplete text."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import math

import numpy as np

from audit_clarification_contrasts import compare_arms
from audit_clarification_ranking import order
from audit_context_record import check, read
from audit_long_studies import deltas, verify
from replay_context_studies import EVIDENCE, compare, digest, write
from validate_clause_evidence import clauses, fit, representation
from verify_formula_records import sensitivity, summarize, verify_decisions


def numeric():
    parts = [["x", "y", "z"], ["y"]]
    full = np.array([[1., 0.], [0., 1.]])
    cache = {("x", None): full[0], ("y", None): full[1], ("z", None): -full[0]}
    pooled = np.array([[0., 1.], [0., 1.]])
    examples = {"full": full, "mean": pooled, "joint": np.hstack([full, pooled])/math.sqrt(2),
                "position": np.array([[1., 0., -1., 0.], [0., 1., 0., 1.]])/math.sqrt(2)}
    for k, expected in examples.items():
        np.testing.assert_allclose(representation(full, parts, cache, k), expected, atol=1e-12)
    x = np.array([[0., 1.], [1., -1.], [1., 1.], [3., -1.], [1., 2.]])
    rows = [dict(split="train", template=g, label=label) for g, label in zip("aabbc", ["skip"]*2+["clarify"]*3)]
    # Independent free-intercept augmented system, across both same-template pairs.
    z = np.column_stack((x, np.ones(5)))
    errors = {}
    for key in ("000", "101"):
        w = np.sqrt([.25, .25] + ([1/6]*3 if key == "000" else [1/8, 1/8, .25]))
        a = [z*w[:, None], np.eye(2, 3)*math.sqrt(.001)]
        b = [w * np.array([-1., -1., 1., 1., 1.]), np.zeros(2)]
        if key == "101":
            a.append(np.stack([(z[j]-z[j+1])*w[j]/math.sqrt(2) for j in (0, 2)]))
            b.append(np.zeros(2))
        solution = np.linalg.lstsq(np.vstack(a), np.concatenate(b), rcond=None)[0]
        mu, v = fit(rows, x, key)
        errors[key] = float(np.max(np.abs((x-mu)@v-z@solution)))
    check(max(errors.values()) < 1e-10, "Clause readout fixture failed")
    return errors


def deletion_summary(parts, margins, omitted):
    values = []
    for p, margin, pair in zip(parts, margins, omitted, strict=True):
        check(len(p) > 0 and clauses("".join(p)) == p, "Broken clause boundaries")
        if len(p) == 1:
            check(pair is None, "Cannot delete last remaining clause")
            continue
        check(pair is not None and len(pair) == 2 and all(math.isfinite(s) for s in [margin, *pair]),
              "Missing or invalid deletion score")
        values.append((margin, *pair))
    out = dict(total=len(parts), comparable=len(values))
    for i, k in enumerate(("first", "last"), 1):
        out[k] = dict(mean_delta=math.fsum(row[0]-row[i] for row in values)/len(values) if values else None,
                      positive_to_negative=sum(row[0] >= 0 > row[i] for row in values),
                      negative_to_positive=sum(row[0] < 0 <= row[i] for row in values))
    return out


def deletion_by_group(data, setting, k, groups):
    score = data["results"]["full_"+setting][k]
    out = {}
    for label, idx in groups.items():
        out[label] = deletion_summary(*[[values[i] for i in idx] for values in
                                         (data["clauses"][k], score["margins"], data["deletions"][setting][k])])
    return out


def coverage(score):
    groups = defaultdict(Counter)
    for p, s in zip(score["predictions"], score["margins"], strict=True):
        family = p["id"].rsplit("-", 1)[0]
        for name in (family, p["execution"]):
            groups[name].update(total=1, binary_correct=int((s >= 0) == (p["gold_action"] == "clarify")),
                                correct=int(p["gold_action"] == p["final_action"]))
    check(len(groups) == 28 and all(row["total"] == (8 if k.startswith("coverage-") else 48)
                                    for k, row in groups.items()), "Incomplete template counts")
    return groups


def audit():
    data, log = verify("clause-evidence", "")
    replay, second = verify("clause-evidence", "-repeat")
    count = compare(data, replay)
    prev, record = verify("class-balance", "")
    first, _ = verify("missing-arguments", "")
    check(record["result_sha256"] == data["prior_sha256"] and data["inputs"] == prev["inputs"], "Input drift")
    base, c = first["results"]["base"], first["results"]["C"]
    cases = read(EVIDENCE / "formula-checks-2026-12-12.json")["posthoc_C"]["original_clarify"]["cases"]
    loss_ids = set(deltas(base["independent"], c["independent"])["lost"])
    bad = [j for j, p in enumerate(base["independent"]["predictions"]) if p["id"] in loss_ids]
    check(len(bad) == 27 and len({tuple(data["clauses"]["independent"][i]) for i in bad}) == 1,
          "Known manual error support changed")
    check(set(data["results"]) == {view+"_"+s for view in ("full", "mean", "joint", "position")
                                   for s in ("000", "101")}, "Missing representation")
    deletions, results, support = {}, {}, {}
    for k, panel in base.items():
        support[k] = Counter(len(p) for p in data["clauses"][k])
        check(len(data["clauses"][k]) == panel["total"], "Unexpected clause count")
    for setting in ("000", "101"):
        out = {}
        for k, panel in base.items():
            groups = defaultdict(list)
            for j, p in enumerate(panel["predictions"]):
                groups[p["gold_action"]].append(j)
                if k == "coverage":
                    family = p["id"].rsplit("-", 1)[0]
                    check(int(family.split("-")[-1])-1 == data["coverage_folds"][j], "Wrong held-out fold")
                    groups[family].append(j)
            if k == "independent":
                groups["manual"] = bad
            out[k] = deletion_by_group(data, setting, k, groups)
        deletions[setting] = out
    for arm, panels in data["results"].items():
        view, setting = arm.split("_")
        ref = prev["results"][setting]
        ledger = {}
        check(set(panels) == set(base), "Wrong panels")
        for k, score in panels.items():
            verify_decisions(base[k], score)
            ledger[k] = summarize(base[k], score, "vs_base")
            ledger[k]["vs_full"] = summarize(ref[k], score, "vs_full")["changes"]
            ledger[k]["vs_C"] = summarize(c[k], score, "vs_C")["changes"]
            if view == "full":
                check(score["predictions"] == ref[k]["predictions"], "Historical action drift")
                np.testing.assert_allclose(score["margins"], ref[k]["margins"], rtol=0, atol=1e-6)
        score = panels["long"]
        index = {p["id"]: dict(**p, margin=m, visible="".join(pieces)) for p, m, pieces in
                 zip(score["predictions"], score["margins"], data["clauses"]["long"], strict=True)}
        positive = [{**r, **index[r["id"]]} for r in cases]
        distinct = {r["visible"]: r["margin"] for r in positive}
        negative = [panels["independent"]["margins"][i] for i in bad]
        check(len(distinct) == 76 and max(negative)-min(negative) < 1e-9, "Visible duplicate changed")
        losses = len(set(ledger["independent"]["changes"]["lost"]) & loss_ids)
        groups = coverage(panels["coverage"])
        old = coverage(ref["coverage"])
        diff = [groups[k]["correct"]-old[k]["correct"] for k in ("retrieve", "clarify")]
        results[arm] = dict(ledger=ledger, coverage=groups, held_improved=min(diff) >= 0 and max(diff) > 0,
                            vs_C=compare_arms(panels, c), vs_base=compare_arms(panels, base),
                            vs_full=compare_arms(panels, ref), F33=sensitivity(positive),
                            F37_unique=order(list(distinct.values()), negative[:1]),
                            F37_rows=order([r["margin"] for r in positive], negative), manual_losses=losses,
                            joint=(not losses and score["by_execution"]["clarify"]["correct"] >= 41 and
                                   score["whole"]["correct"] >= 33 and panels["independent"]["whole"]["correct"] >= 51))
    return dict(script_sha256=digest(Path(__file__)), original=log["result_sha256"], repeat=second["result_sha256"],
                replay_rows=count, fixture=numeric(), clause_counts=support, deletions=deletions, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    value = audit()
    write(args.output, value)
    print(value["replay_rows"], value["fixture"], [k for k, v in value["results"].items() if v["held_improved"]])
