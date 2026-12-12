"""Recount R14 decisions, both decompositions and every one-template perturbation."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from audit_clarification_contrasts import compare_arms
from audit_clarification_ranking import order
from audit_context_record import check, read
from audit_long_studies import deltas, verify
from replay_context_studies import EVIDENCE, compare, digest, write
from validate_template_attribution import solve
from verify_formula_records import sensitivity, summarize, verify_decisions


def fixture():
    # Uneven group support. Independent free-intercept solve with explicit template masses.
    counts = [1, 2, 3, 1, 3]
    names = ["a/X", "a/Y", "b/Z", "a/Q", "b/W"]
    labels = ["clarify", "clarify", "clarify", "retrieve", "skip"]
    rows = [dict(template=g, label=t, split="train")
            for g, t, n in zip(names, labels, counts, strict=True) for _ in range(n)]
    x = np.arange(len(rows), dtype=float)
    x = np.column_stack([np.sin(x), np.cos(2*x), x / 3.])
    a = np.column_stack([x, np.ones(len(x))])
    y = np.array([1.]*6 + [-1.]*4)
    cases = {"row": [1/12, 2/12, 3/12, 1/8, 3/8], "source": [1/12, 2/12, 1/4, 1/4, 1/4],
             "template": [1/6, 1/6, 1/6, 1/4, 1/4], "nested": [1/8, 1/8, 1/4, 1/4, 1/4],
             "half": [1/10, 1/10, 3/10, 1/8, 3/8]}
    errors = {}
    for mode, totals in cases.items():
        w = np.repeat(np.array(totals) / counts, counts)
        design = np.vstack([np.sqrt(w)[:, None]*a, np.sqrt(.001)*np.eye(3, 4)])
        response = np.concatenate([np.sqrt(w)*y, np.zeros(3)])
        expected = a @ np.linalg.lstsq(design, response, rcond=None)[0]
        mu, v, _, direct, residual = solve(x, rows, mode if mode != "half" else "row",
                                           "a/Y" if mode == "half" else None, explain=True)
        out = [(x-mu) @ b for b in (v, direct.sum(axis=1), residual.sum(axis=1))]
        errors[mode] = float(max(np.max(np.abs(pred-expected)) for pred in out))
    check(max(errors.values()) < 1e-10, "F38-F41 fixture failure")
    return errors


def check_weights(report):
    inv = report["inventory"]
    for mode, folds in report["mass_by_fold"].items():
        check(set(folds) == {str(i) for i in range(6)} | {"None"}, "Missing fold")
        for f, mass in folds.items():
            expected = {g for g in inv if not g.startswith("coverage/") or f == "None"
                        or not g.endswith("-"+str(int(f)+1))}
            check(set(mass) == expected and min(mass.values()) > 0, "Template scope or mass invalid")
            for flag in (True, False):
                subset = [g for g in mass if (inv[g]["label"] == "clarify") == flag]
                check(abs(sum(mass[g] for g in subset)-.5) < 1e-12, "Wrong class mass")
                pools = defaultdict(list)
                for g in subset:
                    pools[g.split("/")[0] if mode in ("source", "nested") else "all"].append(g)
                for groups in pools.values():
                    total = sum(mass[g] for g in groups)
                    check(abs(total-.5/len(pools)) < 1e-12, "Wrong source mass")
                    unit = [mass[g] / (inv[g]["count"] if mode in ("source", "row") else 1) for g in groups]
                    check(max(unit)-min(unit) < 1e-12, "Within-source imbalance")


def rescore(base, ref, scores):
    check(len(scores) == base["total"] and np.isfinite(scores).all(), "Unexpected score")
    rows = []
    for p, used, margin in zip(base["predictions"], base["use_mask"], scores, strict=True):
        rows.append(dict(p, final_action="clarify") if not used and margin >= 0 else p)
    changes = deltas(ref, {"predictions": rows})
    return dict(correct=sum(r["gold_action"] == r["final_action"] for r in rows),
                by_gold=Counter(r["gold_action"] for r in rows if r["gold_action"] == r["final_action"]),
                changes=changes)


def audit():
    data, log = verify("template-attribution", "")
    rerun, repeat = verify("template-attribution", "-repeat")
    n = compare(data, rerun)
    study, study_log = verify("clarification-contrasts", "")
    previous, prev_log = verify("missing-arguments", "")
    check(data["prior_sha256"] == study_log["result_sha256"] and
          study["prior_sha256"] == prev_log["result_sha256"], "Prior hash drift")
    check(data["inputs"] == study["inputs"] and data["inventory"] == study["inventory"], "Input drift")
    check(set(data["results"]) == set(data["mass_by_fold"]) == {"row", "source", "template", "nested"},
          "Weighting mode drift")
    check_weights(data)
    base, ref = previous["results"]["base"], study["results"]["plain_pooled"]
    check(all(data["results"]["row"][k]["predictions"] == ref[k]["predictions"] for k in ref), "Prior drift")
    raw = read(EVIDENCE / "formula-checks-2026-12-12.json")["posthoc_C"]["original_clarify"]["cases"]
    long = [i for i, r in enumerate(ref["long"]["predictions"]) if r["gold_action"] == "clarify"]
    shown = study["visible_long"]
    unique = list({shown[ref["long"]["predictions"][i]["id"]]: i for i in long}.values())
    ids = set(deltas(base["independent"], ref["independent"])["lost"])
    bad = [i for i, r in enumerate(ref["independent"]["predictions"]) if r["id"] in ids]
    check((len(long), len(unique), len(bad)) == (123, 76, 27), "Contrast scope drift")
    contrasts = {}
    for mode, panels in data["results"].items():
        check(set(panels) == set(ref), "Panel count drift")
        ledger = {}
        for k, score in panels.items():
            verify_decisions(base[k], score)
            ledger[k] = summarize(base[k], score, "vs_base")
            ledger[k]["vs_C"] = summarize(ref[k], score, "vs_C")["changes"]
        lookup = {r["id"]: dict(**r, margin=m) for r, m in zip(panels["long"]["predictions"],
                                                               panels["long"]["margins"], strict=True)}
        pos = panels["long"]["margins"]
        neg = [panels["independent"]["margins"][i] for i in bad]
        check(max(neg)-min(neg) < 1e-10, "Identical errors changed")
        contrasts[mode] = dict(ledger=ledger, vs_base=compare_arms(panels, base), vs_C=compare_arms(panels, ref),
                               F33=sensitivity([{**r, **lookup[r["id"]]} for r in raw]),
                               F37_rows=order([pos[i] for i in long], neg),
                               F37_unique=order([pos[i] for i in unique], neg[:1]),
                               manual_lost=len(ids & set(ledger["independent"]["changes"]["lost"])))
    info = data["attribution"]
    groups = info["groups"]
    panels = set(ref)-{"coverage"}
    check(set(info["contributions"]) == panels and sorted(info["half_margins"]) == groups ==
          sorted(data["inventory"]) and len(groups) == 45, "Attribution scope changed")
    errors = {}
    for k, terms in info["contributions"].items():
        check(set(terms) == {"F38", "F39"}, "Incomplete decomposition")
        for method, matrix in terms.items():
            values = np.array(matrix)
            check(values.shape == (ref[k]["total"], len(groups)) and np.isfinite(values).all(), "Matrix drift")
            errors[k+"_"+method] = float(np.max(np.abs(values.sum(axis=1)-ref[k]["margins"])))
    check(max(errors.values()) < 1e-8, "Decomposition failed")
    estimates = {}
    for j, g in enumerate(groups):
        half = info["half_margins"][g]
        check(set(half) == panels, "Half-weight panel drift")
        scores = {}
        for k, idx in (("long", long), ("long_unique", unique), ("manual", bad)):
            panel = "independent" if k == "manual" else "long"
            terms = info["contributions"][panel]
            scores[k] = {method: float(np.mean([matrix[i][j] for i in idx])) for method, matrix in terms.items()}
            scores[k]["F40"] = float(np.mean([ref[panel]["margins"][i]-half[panel][i] for i in idx]))
            scores[k]["half_score"] = float(np.mean([half[panel][i] for i in idx]))
        estimates[g] = dict(scores=scores, effects={k: rescore(base[k], ref[k], half[k]) for k in sorted(panels)})
    return dict(code_sha256=digest(Path(__file__)), original=log["result_sha256"], repeat=repeat["result_sha256"],
                replay_rows=n, half_replay_rows=sum(ref[k]["total"] for k in panels)*len(groups),
                formula_errors=fixture(), reconstruction=errors, modes=contrasts, templates=estimates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit()
    write(args.output, result)
    print("Verified", result["replay_rows"], result["half_replay_rows"], max(result["formula_errors"].values()))
