"""Independently audit the R13 margins, F33 matched observations and registered decision rule."""
import argparse
from collections import defaultdict
from itertools import combinations
import math
from pathlib import Path
import re

import numpy as np

from audit_context_record import check, read
from audit_long_studies import verify, deltas
from independent_long_development import build_requests
from replay_context_studies import EVIDENCE, compare, digest, write
from validate_clarification_contrasts import fit
from verify_formula_records import breakdown, sensitivity, summarize, verify_decisions


def fixture():
    # No business text or real training inputs. Solve for a free intercept via a different factorization.
    x = np.array([[1., 2.], [0., 1.], [1., -1.], [3., 1.], [2., 0.], [2., 1.]])
    rows = [dict(split="train", label=k, template=k, triple=i)
            for i in (0, 1) for k in ("clarify", "retrieve", "skip")]
    z = np.column_stack([x, np.ones(6)])
    y = np.array([1., -1., -1., 1., -1., -1.])
    errors = {}
    for head, idx, pairs in [("pooled", list(range(6)), [(0, 1), (0, 2), (3, 4), (3, 5)]),
                             ("retrieve", [0, 1, 3, 4], [(0, 1), (3, 4)]),
                             ("skip", [0, 2, 3, 5], [(0, 2), (3, 5)])]:
        mean, coef, _ = fit(x, rows, head)
        scale = np.sqrt([.25 if y[i] == 1 else .5/(len(idx)-2) for i in idx])
        for key, v in coef.items():
            a = [scale[:, None]*z[idx], np.eye(2, 3)*math.sqrt(.001)]
            b = [scale*y[idx], np.zeros(2)]
            if key in ("pair", "combined"):
                a.append(np.stack([z[i]-z[j] for i, j in pairs])*math.sqrt(.05/len(pairs)))
                b.append(np.full(len(pairs), 2*math.sqrt(.05/len(pairs))))
            if key in ("variance", "combined"):
                # Two rows per template, hence each deviation is half the difference.
                a.append(scale[:, None] * np.stack([(z[i]-z[(i+3) % 6])/2 for i in idx]))
                b.append(np.zeros(len(idx)))
            expected = z @ np.linalg.lstsq(np.vstack(a), np.concatenate(b), rcond=None)[0]
            errors[f"{key}_{head}"] = float(np.max(np.abs(expected - (x-mean) @ v)))
    check(max(errors.values()) < 1e-11, "F34/F35 numerical error")
    return errors


def compare_arms(candidate, ref):
    def indicators(r):
        return dict(long=r["long"]["whole"]["correct"], independent=r["independent"]["whole"]["correct"],
                    **{k:r["long"]["by_execution"][k]["correct"] for k in ("retrieve", "live_tool", "clarify")},
                    **{k:r["independent"][k]["correct"] for k in ("focus", "anchors")},
                    **{k:r[k]["correct"] for k in ("short", "binding", "free", "direct", "coverage")},
                    direct_whole=r["direct"]["whole"]["correct"])
    a, b = indicators(candidate), indicators(ref)
    delta = {k: a[k]-b[k] for k in a}
    whole = min(delta["long"], delta["independent"]) >= 0 and max(delta["long"], delta["independent"]) > 0
    return dict(delta=delta, two_panels=whole, strict=whole and min(delta.values()) >= 0)


def visible_audit(cases, visible):
    check(set(visible) == {r["id"] for r in cases}, "Wrong visible input scope")
    by_text, groups = {}, defaultdict(list)
    for r in cases:
        shown = visible[r["id"]]
        pieces = re.fullmatch(r"(仅在上一项成功完成后，)?(沿用背景材料指定的同一租户，)?"
                              r"([^，]+?)记录要求汇总(.+?)，但没有提供查询的起止时间。", r["text"]).groups()
        check(shown == pieces[2]+"记录要求汇总"+pieces[3]+"，但没有提供查询的起止时间。", "Unexpected cleanup")
        by_text[pieces] = shown
        groups[shown].append((r["final_action"], r["margin"]))
    matches = {}
    for j, field in enumerate(("dependency", "tenant", "record", "subject")):
        pairs = [(a, b) for a, b in combinations(by_text, 2) if a[:j]+a[j+1:] == b[:j]+b[j+1:]]
        matches[field] = dict(pairs=len(pairs), same_input=sum(by_text[a] == by_text[b] for a, b in pairs))
    for values in groups.values():
        check(len({a for a, _ in values}) == 1 and max(v for _, v in values)-min(v for _, v in values) <= 1e-6,
              "Visible duplicate changed")
    return dict(raw_distinct=len(by_text), visible_distinct=len(groups), matched=matches)


def audit():
    first, log = verify("clarification-contrasts", "")
    second, repeat = verify("clarification-contrasts", "-repeat")
    count = compare(first, second)
    prior, source = verify("missing-arguments", "")
    check(first["prior_sha256"] == source["result_sha256"], "Prior changed")
    base, c = prior["results"]["base"], prior["results"]["C"]
    raw = read(EVIDENCE / "formula-checks-2026-12-12.json")["posthoc_C"]
    cases = raw["original_clarify"]["cases"]
    visible = visible_audit(cases, first["visible_long"])
    expected = {a+"_"+b for a in ("plain", "pair", "variance", "combined") for b in ("pooled", "routed", "both")}
    check(set(first["results"]) == expected, "Missing arm")
    reference_losses = set(deltas(base["independent"], c["independent"])["lost"])
    ledger = {}
    for arm, panels in first["results"].items():
        loss, rule = arm.split("_")
        check(set(panels) == set(base), "Panel scope drift")
        details = {}
        for k, panel in panels.items():
            ref, margins = base[k], first["heads"][loss][k]
            check(all(len(v) == panel["total"] and all(map(math.isfinite, v)) for v in margins.values()),
                  "Invalid component margins")
            for j, prev in enumerate(ref["predictions"]):
                origin = prev["final_action"]
                if rule == "both":
                    decision = min(margins["retrieve"][j], margins["skip"][j])
                elif rule == "routed" and origin in ("retrieve", "skip"):
                    decision = margins[origin][j]
                else:
                    decision = margins["pooled"][j]
                check(decision == panel["margins"][j], "F36 mismatch")
            verify_decisions(ref, panel)
            details[k] = summarize(ref, panel, "vs_base")
            details[k]["changes_vs_C"] = summarize(c[k], panel, "vs_C")["changes"]
            if arm == "plain_pooled":
                check(panel["predictions"] == c[k]["predictions"], "C action drift")
                np.testing.assert_allclose(panel["margins"], c[k]["margins"], atol=1e-6, rtol=0)
        updated = {p["id"]: dict(**p, margin=m) for p, m in zip(panels["long"]["predictions"],
                                                               panels["long"]["margins"], strict=True)}
        rows = [{**r, **updated[r["id"]]} for r in cases]
        check(visible_audit(rows, first["visible_long"]) == visible, "Visible scope drift")
        losses = set(details["independent"]["changes"]["lost"])
        affected = breakdown(panels["independent"], build_requests(), losses)
        check(len(affected["cases"]) == len(losses), "Independent scope changed")
        ledger[arm] = dict(vs_C=compare_arms(panels, c), vs_base=compare_arms(panels, base), F33=sensitivity(rows),
                           same_losses_as_C=reference_losses == losses,
                           affected_families=sorted({r["family"] for r in affected["cases"]}),
                           focus_losses=sum(r["focus"] for r in affected["cases"]), panels=details)
    return dict(code_sha256=digest(Path(__file__)), original_sha256=log["result_sha256"],
                repeat_sha256=repeat["result_sha256"], replay_rows=count, visible=visible,
                fixture_max_errors=fixture(), ledger=ledger)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    result = audit()
    write(parser.parse_args().output, result)
    print("Replayed", result["replay_rows"], "Strict improvements over C",
          [k for k, v in result["ledger"].items() if v["vs_C"]["strict"]])
