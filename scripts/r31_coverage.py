"""Training-only inventory and separate archived W development error attribution."""

from collections import defaultdict, Counter
from pathlib import Path
import json
import hashlib
import unicodedata
import re
import random
import itertools
from plan_accuracy_latency import repair_bound

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "reports/evidence"
OUT = EV / "r31-coverage"
LABELS = ("retrieve", "skip", "clarify")
AUX = ("unique", "user_missing", "belongs", "sufficient", "valid")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def save(p, x):
    Path(p).write_text(
        json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def lines(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines()]


def read(p):
    return json.loads(Path(p).read_text())


def group(rows, key):
    out = defaultdict(list)
    for r in rows:
        out[key(r)].append(r)
    return out


def norm(x):
    return "".join(
        c for c in unicodedata.normalize("NFKC", x).casefold() if c.isalnum()
    )


def require(b, msg):
    if not b:
        raise ValueError(msg)


def sources():
    import weight_language as w
    from validate_context_dispatch import (
        constant_lines,
        history,
        query,
        training_requests,
        project_all,
        AutoTokenizer,
    )
    from run_factor_readouts import factors
    from independent_long_development import build_requests
    from run_context_applicability import OLD
    from enterprise_router.long_task import plan_request
    from laya.common import serialize_state

    data, pairs, _, _, ctx, _, _ = w.prepare()
    tok = AutoTokenizer.from_pretrained(w.MODEL / "tokenizer", local_files_only=True)
    relation = project_all(training_requests(), tok)
    old = {}
    b, s, _ = factors("train")
    cn = dict(
        zip(
            [r["id"] for r in data["C_train"] + data["N_train"]], zip(b, s), strict=True
        )
    )
    for k, rows in {
        **{
            name: lines(ROOT / name / "train.jsonl")
            for name in ("data", "data-v2", "data-v3")
        },
        **{
            name: data[name]
            for name in ("coverage", "long_train", "C_train", "N_train")
        },
        "context": ctx,
        "relation": relation,
    }.items():
        const = constant_lines(data["long_train"])
        old[k] = []
        for i, r in enumerate(rows):
            require(r["split"] == "train", k)
            q, h = pairs[k][i] if k in cn_sources else (query(r), history(r, const))
            aux = [None] * 5
            if r["id"] in cn:
                bound, enough = cn[r["id"]]
                aux = [
                    int(bound),
                    int(not bound),
                    None,
                    int(enough) if bound and enough is not None else None,
                    None,
                ]
            fam = r.get("scenario_family_id", r.get("group_id"))
            req = r.get("request_id", r["id"])
            old[k].append(
                dict(
                    id=r["id"],
                    family=fam,
                    request=req,
                    conversation=r.get("conversation_id", fam),
                    source=k,
                    split="train",
                    domain=r.get("domain", "unknown"),
                    q=q,
                    h=h,
                    action=r["label"],
                    execution=r.get("expected_execution", "unknown"),
                    aux=aux,
                    focus=r.get("is_focus"),
                    version_chain=fam if k == "N_train" else None,
                    task_clear=r.get("task_clear"),
                    template=r.get("template_family"),
                    rule=r.get("rule_family"),
                )
            )
    meta = read(OLD / "local-labels.json")
    dev = {}
    for k in w.EVAL:
        dev[k] = []
        for m, (q, h), r in zip(
            [m for m in meta if m["panel"] == k], pairs[k], data[k], strict=True
        ):
            require(m["id"] == r["id"] and m["gold"] == r["label"], k)
            dev[k].append(
                dict(
                    id=m["id"],
                    family=m["family"],
                    request=m["request"],
                    source=k,
                    split="development",
                    domain=m["domain"],
                    q=q,
                    h=h,
                    action=m["gold"],
                    execution=m["execution"],
                    focus=m.get("is_focus"),
                )
            )
    dev["language"] = [
        dict(
            id=str(i),
            family=r["family"],
            request=str(i),
            source="language",
            split="development",
            domain=r["kind"],
            q=r["q"],
            h=r["h"],
            action=r["action"],
            execution="unknown",
        )
        for i, r in enumerate(w.language())
    ]
    structure = {}
    for k, raw in [
        ("long", lines(ROOT / "data-v3-long/validation.jsonl")),
        ("independent", build_requests()),
    ]:
        counts = Counter()
        for r in raw:
            plan = plan_request(r["state"][-1]["content"], tok)
            counts[
                plan.get("reason")
                or (
                    "matched_text"
                    if [x["text"] for x in plan["tasks"]]
                    == [x["text"] for x in r["subtasks"]]
                    else "changed"
                )
            ] += 1
        structure[k] = counts
    for k, rows in {**old, **dev}.items():
        lengths = [
            len(e)
            for e in tok(
                [
                    serialize_state(
                        w.states(*([r["h"], r["q"]] if r["h"] else [r["q"]]))["state"]
                    )
                    for r in rows
                ],
                add_special_tokens=True,
            )["input_ids"]
        ]
        structure[k + "_projected"] = dict(
            max_tokens=max(lengths),
            over256=sum(t > 256 for t in lengths),
            over128=sum(t > 128 for t in lengths),
        )
    return old, dev, structure


cn_sources = ("C_train", "N_train")


def folds(rows, seed=42):
    families = sorted({r["family"] for r in rows})
    random.Random(seed).shuffle(families)
    return {k: i % 4 for i, k in enumerate(families)}


def keys(r):
    q = r["q"].strip()
    token = re.search(r"[A-Z0-9]", q)
    return (
        len(q) // 10,
        q[-1] if q and unicodedata.category(q[-1]).startswith("P") else "",
        bool(r["h"]),
        3 * token.start() // len(q) if token else -1,
        "".join(c for c in q if unicodedata.category(c).startswith("P")),
    )


def shortcut(rows, fold):
    cols = ["length", "punctuation", "history", "id_position", "punctuation_sequence"]
    combos = {"prior": (), "all": range(5)}
    for i, name in enumerate(cols):
        combos[name] = (i,)
        combos["without_" + name] = [
            j for j in range(5) if j != i and not (i in (1, 4) and j in (1, 4))
        ]
    result = {}
    features = [keys(r) for r in rows]
    for name, cols in combos.items():
        hits = miss = 0
        x = [tuple(t[i] for i in cols) for t in features]
        for i in range(4):
            vote = defaultdict(Counter)
            prior = Counter()
            for r, k in zip(rows, x):
                if fold[r["family"]] != i:
                    vote[k][r["action"]] += 1
                    prior[r["action"]] += 1
            for r, k in zip(rows, x):
                if fold[r["family"]] == i:
                    miss += k not in vote
                    hits += (
                        max(LABELS, key=vote.get(k, prior).__getitem__) == r["action"]
                    )
        result[name] = [hits, miss]
    return result


def coverage(rows):
    fold = folds(rows)
    counts = {}
    for key, other in (("q", "h"), ("h", "q")):
        c = Counter({a + ">" + b: 0 for a in LABELS for b in LABELS})
        for v in group(rows, lambda r: (r["family"], norm(r[key]))).values():
            if key == "h" and not v[0]["h"]:
                continue
            for a, b in itertools.combinations(v, 2):
                if norm(a[other]) != norm(b[other]):
                    c[a["action"] + ">" + b["action"]] += 1
        counts["fixed_" + key] = c
    fs = group(rows, lambda r: r["family"])
    changed = Counter()
    for family in fs.values():
        if len({r["request"] for r in family}) < 2:
            continue
        same = [
            v
            for v in group(family, lambda r: norm(r["q"])).values()
            if len({norm(r["h"]) for r in v}) > 1
        ]
        if same:
            changed[sum(len({r["action"] for r in v}) > 1 for v in same)] += 1

    def unique(k):
        return len({r[k] for r in rows if r.get(k) is not None})

    return dict(
        sha256=digest(rows),
        rows=len(rows),
        normalized=len({(norm(r["q"]), norm(r["h"])) for r in rows}),
        requests=unique("request"),
        conversations=unique("conversation"),
        families=len(fs),
        known_version_chains=unique("version_chain"),
        task_clear_known=sum(r.get("task_clear") is not None for r in rows),
        history=sum(bool(r["h"]) for r in rows),
        actions=Counter(r["action"] for r in rows),
        aux={k: Counter(str(r["aux"][i]) for r in rows) for i, k in enumerate(AUX)},
        transition=counts,
        changed_queries_per_matched_family=changed,
        shortcut_hits_unseen=shortcut(rows, fold),
        fold=fold,
    )


def errors(dev):
    archive = read(EV / "semantic-recovery-2026-12-12/results.json")["panels"]
    thresholds = read(ROOT / "reports/evaluation-protocol-v3.json")["thresholds"]
    out = {}
    for k, rows in dev.items():
        if k == "language":
            continue
        require([r["id"] for r in rows] == archive[k]["ids"], k)
        routes = archive[k]["actions"]["W"]
        items = []
        for r, a in zip(rows, routes, strict=True):
            err = (
                "ok"
                if a == r["action"]
                else "miss"
                if r["action"] == "clarify"
                else "extra"
                if a == "clarify"
                else "swap"
            )
            items.append(dict(**r, err=err, guess=a))
        requests = list(group(items, lambda r: r["request"]).values())
        bins = Counter(map(len, requests))
        result = dict(
            errors=Counter(r["err"] for r in items),
            focus=Counter(sum(bool(r.get("focus")) for r in g) for g in requests)
            if k == "independent"
            else None,
            upper={},
        )
        for n in range(4):
            for fix in itertools.combinations(("miss", "extra", "swap"), n):
                c = {
                    b: sum(
                        len(g) == b
                        and all(r["err"] == "ok" or r["err"] in fix for r in g)
                        for g in requests
                    )
                    for b in bins
                }
                result["upper"]["+".join(fix) or "W"] = (
                    repair_bound(bins, c, thresholds) if len(bins) > 1 else c
                )
        out[k] = result
    return out


if __name__ == "__main__":
    old, dev, structure = sources()
    paths = [
        ROOT / n / "train.jsonl" for n in ("data", "data-v2", "data-v3", "data-v3-long")
    ] + [
        Path(__file__),
        ROOT / "docs/plans/r31-r35-execution.md",
        EV / "semantic-recovery-2026-12-12/results.json",
        EV / "consumer-decisions-2026-12-12/local-labels.json",
        ROOT / "reports/evaluation-protocol-v3.json",
    ]
    save(
        OUT / "inventory.json",
        dict(
            inputs={str(p.relative_to(ROOT)): sha(p) for p in paths},
            coverage={k: coverage(rows) for k, rows in old.items()},
            packing=structure,
            ceilings=errors(dev),
        ),
    )
    save(OUT / "train.json", old)
    save(OUT / "development.json", dev)
    print({k: len(v) for k, v in old.items()}, structure)
