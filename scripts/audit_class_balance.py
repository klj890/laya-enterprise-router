"""Audit R15 held-out predictions and registered factorial contrasts."""
import argparse
from pathlib import Path

import numpy as np

from audit_clarification_contrasts import compare_arms
from audit_clarification_ranking import order
from audit_context_record import check, read
from audit_long_studies import deltas, verify
from replay_context_studies import EVIDENCE, compare, digest, write
from validate_class_balance import fit
from verify_formula_records import sensitivity, summarize, verify_decisions

CELLS = ("000", "001", "010", "011", "100", "101", "110", "111")


def contrasts(y):
    check(set(y) == set(CELLS), "Incomplete factorial table")
    a, b, c, d, e, f, g, h = (y[k] for k in CELLS)
    return dict(positive=((e-a)+(f-b)+(g-c)+(h-d))/4,
                negative=((c-a)+(d-b)+(g-e)+(h-f))/4,
                interaction_without_variance=g-e-c+a, interaction_with_variance=h-f-d+b)


def numerical():
    # Explicit unpenalized intercept. Unequal numbers per template on both sides.
    groups = ["a/U"]*3+["b/V"]+["a/W"]+["b/X"]*2
    rows = [dict(split="train", template=g, label="clarify" if i < 4 else "retrieve") for i, g in enumerate(groups)]
    x = np.array([[1., 0.], [2., 3.], [1., 2.], [1., 4.], [2., 0.], [0., 3.], [-2., 3.]])
    z = np.column_stack((x, np.ones(7)))
    y = np.array([1.]*4 + [-1.]*3)
    estimates = fit(rows, x)
    errors = {}
    for k in CELLS:
        wpos = [1/12]*3+[1/4] if k[0] == "1" else [1/8]*4
        wneg = [1/4, 1/8, 1/8] if k[1] == "1" else [1/6]*3
        w = np.sqrt(wpos + wneg)
        a = [w[:, None]*z, np.sqrt(.001)*np.eye(2, 3)]
        b = [w*y, np.zeros(2)]
        if k[2] == "1":
            # Sum of squared deviations equals sum of all unordered squared differences / group size.
            for group in ([0, 1, 2], [5, 6]):
                for i in group:
                    for j in group:
                        if i < j:
                            a.append(((z[i]-z[j])*w[i]/np.sqrt(len(group)))[None, :])
                            b.append(np.zeros(1))
        expected = z @ np.linalg.lstsq(np.vstack(a), np.concatenate(b), rcond=None)[0]
        mu, v = estimates[k]
        errors[k] = float(np.max(np.abs((x-mu) @ v - expected)))
    check(max(errors.values()) < 1e-10, "F42 fixture drift")
    return errors


def audit():
    study, log = verify("class-balance", "")
    copy, repeat = verify("class-balance", "-repeat")
    records = compare(study, copy)
    prev, link = verify("template-attribution", "")
    old, r13 = verify("clarification-contrasts", "")
    first, r12 = verify("missing-arguments", "")
    check(study["prior_sha256"] == link["result_sha256"] and prev["prior_sha256"] == r13["result_sha256"]
          and old["prior_sha256"] == r12["result_sha256"] and study["inputs"] == prev["inputs"], "Lineage drift")
    base, c = first["results"]["base"], first["results"]["C"]
    controls = {"000": c, "001": old["results"]["variance_pooled"], "110": prev["results"]["template"]}
    cases = read(EVIDENCE / "formula-checks-2026-12-12.json")["posthoc_C"]["original_clarify"]["cases"]
    losses = set(deltas(base["independent"], c["independent"])["lost"])
    check(len(losses) == 27 and set(study["results"]) == set(CELLS), "Contrast support changed")
    cells, results = {}, {}
    for mode, panels in study["results"].items():
        ledger = {}
        check(set(panels) == set(base), "Unexpected panels")
        for k, panel in panels.items():
            verify_decisions(base[k], panel)
            ledger[k] = summarize(base[k], panel, "vs_base")
            ledger[k]["vs_C"] = summarize(c[k], panel, "vs_C")["changes"]
            if mode in controls:
                ref = controls[mode][k]
                check(panel["predictions"] == ref["predictions"], "Control drift")
                np.testing.assert_allclose(panel["margins"], ref["margins"], atol=1e-6, rtol=0)
        panel = panels["long"]
        merged = {p["id"]: dict(**p, margin=m) for p, m in zip(panel["predictions"], panel["margins"], strict=True)}
        positive = [{**case, **merged[case["id"]]} for case in cases]
        negative = [m for p, m in zip(panels["independent"]["predictions"],
                                       panels["independent"]["margins"], strict=True) if p["id"] in losses]
        check(len(negative) == 27 and max(negative)-min(negative) < 1e-10, "Manual errors misaligned")
        missed = len(set(ledger["independent"]["changes"]["lost"]) & losses)
        unique = {old["visible_long"][p["id"]]:p["margin"] for p in positive}
        check(len(unique) == 76, "Unique inputs changed")
        cells[mode] = dict(long=panel["whole"]["correct"], independent=panels["independent"]["whole"]["correct"],
                           correct=sum(p["final_action"] == "clarify" for p in positive),
                           mean_positive=float(np.mean([p["margin"] for p in positive])), manual=negative[0])
        cell = cells[mode]
        results[mode] = dict(ledger=ledger, vs_base=compare_arms(panels, base), vs_C=compare_arms(panels, c),
                             F33=sensitivity(positive), F37=order(list(unique.values()), negative[:1]),
                             manual_losses=missed, joint=(cell["long"] >= 33 and cell["independent"] >= 51
                                                         and cell["correct"] >= 41 and not missed))
    effects = {k: contrasts({key: row[k] for key, row in cells.items()}) for k in cells["000"]}
    return dict(code_sha256=digest(Path(__file__)), original=log["result_sha256"], repeat=repeat["result_sha256"],
                replay_rows=records, F42_max_errors=numerical(), cells=cells, F43=effects, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit()
    write(args.output, result)
    print(result["replay_rows"], result["F43"], max(result["F42_max_errors"].values()))
