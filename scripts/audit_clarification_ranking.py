"""F37 post-hoc score ordering. No threshold, fit, or new action is produced."""
import argparse
from pathlib import Path

from audit_context_record import check, read
from audit_long_studies import verify, deltas
from independent_long_development import build_requests
from replay_context_studies import EVIDENCE, ROOT, digest, write
from validate_template_transfer import query


def order(positive, negative):
    if not positive or not negative:
        return dict(status="insufficient_support", positives=len(positive), negatives=len(negative))
    return dict(status="ok", positives=len(positive), negatives=len(negative),
                positive_range=[min(positive), max(positive)], negative_range=[min(negative), max(negative)],
                pairs=len(positive)*len(negative), higher=sum(x > y for x in positive for y in negative),
                ties=sum(x == y for x in positive for y in negative),
                all_negatives_at_least_as_high=max(positive) <= min(negative))


def distinct(rows):
    out = {}
    for text, score in rows:
        check(abs(score-out.setdefault(text, score)) < 1e-10, "Inconsistent scores on identical inputs")
    return list(out.values())


def audit():
    study, log = verify("clarification-contrasts", "")
    prior, source = verify("missing-arguments", "")
    check(source["result_sha256"] == study["prior_sha256"], "Baseline mismatch")
    anchor = prior["results"]["base"]["independent"]
    losses = set(deltas(anchor, prior["results"]["C"]["independent"])["lost"])
    text = {}
    for r in build_requests():
        for task in r["subtasks"]:
            key = r["id"]+":"+task["subtask_id"]
            if key in losses:
                text[key] = query(dict(state=r["state"], projection_components=dict(task=task["text"], shared="")))
    check(len(text) == len(losses) == 27, "Wrong error subset")
    results = {}
    for arm, panels in study["results"].items():
        negative, positive, hits = [], [], []
        for k in ("long", "independent"):
            score = panels[k]
            for p, margin in zip(score["predictions"], score["margins"], strict=True):
                if k == "long" and p["gold_action"] == "clarify":
                    pair = (study["visible_long"][p["id"]], margin)
                    positive.append(pair)
                    if p["final_action"] == "clarify":
                        hits.append(pair)
                if k == "independent" and p["id"] in losses:
                    check((p["gold_action"], p["final_action"]) == ("retrieve", "clarify"), "Loss changed")
                    negative.append((text[p["id"]], margin))
        check((len(positive), len(negative)) == (123, 27), "Scope drift")
        results[arm] = {name: dict(rows=order([s for _, s in pos], [s for _, s in negative]),
                                   unique=order(distinct(pos), distinct(negative)))
                        for name, pos in [("all", positive), ("hits", hits)]}
    return dict(scope="Post hoc fixed development errors and clarification scores only",
                plan_sha256=digest(ROOT / "docs/plans/2026-12-12-clarification-ranking.md"),
                code_sha256=digest(Path(__file__)), prior_sha256=log["result_sha256"],
                negative_visible=text, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write(args.output, audit())
