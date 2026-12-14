"""Post-R30 descriptive audit, run from the repository root. JSON to stdout."""

import json
import hashlib
import collections
from pathlib import Path

D = {
    11: "evidence-gate",
    24: "consumer-decisions",
    27: "context-applicability",
    28: "factor-readouts",
    29: "weight-language",
    30: "semantic-recovery",
}
hashes = {}
if not __debug__:
    raise RuntimeError("Verification requires assertions")


def read(k, n="results.json"):
    p = Path("reports/evidence/" + D[k] + "-2026-12-12") / n
    hashes[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    if k == 11:
        assert (
            hashes[str(p)]
            == "5097a0692ff338e5fa274640530f31080e25ea368032fa49fb98e34d373d8e91"
        )
    else:
        m = json.loads(
            (
                Path("reports/evidence") / (D[k] + "-2026-12-12") / "manifest.json"
            ).read_text()
        )
        assert hashes[str(p)] == m[str(p)]
    return (
        [json.loads(r) for r in p.read_text().splitlines()]
        if n.endswith("jsonl")
        else json.loads(p.read_text())
    )


labels = read(24, "local-labels.json")
flash = read(24, "flash-l4/predictions.jsonl")
r11 = read(11)["results"]
r27 = read(27)["panels"]
r28 = read(28)["panels"]
r29 = read(29)["quality"]["panels"]
r30 = read(30)["panels"]
r28ids = read(28, "local.json")["scores"]
r29ids = read(29, "fit.json")["panels"]
P = {}
M = {}
for k in ("short", "long", "independent", "free", "binding"):
    m = M[k] = [r for r in labels if r["panel"] == k]
    ids = [r["id"] for r in m]
    assert (
        ids
        == r27[k]["ids"]
        == r30[k]["ids"]
        == [r["id"] for r in r28ids[k]]
        == [r["id"] for r in r29ids[k]]
    )
    a = P[k] = {}
    for arm in ["body", "task", "both", "task_cos"]:
        v = r11[arm][k]["predictions"]
        assert [(r["id"], r["gold_action"]) for r in v] == [
            (r["id"], r["gold"]) for r in m
        ]
        a["11" + arm] = [r["final_action"] for r in v]
    assert all(
        flash[r["index"]]["index"] == r["index"] and not flash[r["index"]]["truncated"]
        for r in m
    )
    a["d3"] = [flash[r["index"]]["choice"] for r in m]
    for src, arms in [
        (r27, ["native", "Q", "T", "G"]),
        (r28, ["P_BS", "Center_Joint"]),
        (r30, ["W", "AL", "DR", "DL", "CL"]),
    ]:
        for arm in arms:
            a[arm] = src[k]["actions"][arm]
    assert all(
        len(v) == len(m) and set(v) <= {"retrieve", "skip", "clarify"}
        for v in a.values()
    )
    assert a["W"] == r29[k]["actions"]["W"]


def grp(k, v, name="request"):
    d = collections.defaultdict(list)
    for r, x in zip(M[k], v, strict=True):
        d[r[name]].append((r, x, x == r["gold"]))
    return list(d.values())


def good(g):
    return all(x[2] for x in g)


def metric(k, v):
    return sum(good(g) for g in grp(k, v))


def decomp(v):
    req = grp("independent", v)
    fa = [
        (
            good([x for x in g if x[0]["is_focus"]]),
            good([x for x in g if not x[0]["is_focus"]]),
        )
        for g in req
    ]
    full = grp("independent", v, "family")
    ft = sum(good([x for x in g if x[0]["is_focus"]]) for g in full)
    fail = [sum((a, b) == t for a, b in fa) for t in [(1, 1), (0, 1), (1, 0), (0, 0)]]
    return fail + [ft, sum(good(g) for g in full)]


def free(v):
    d = grp("free", v, "family")
    sw = [g for g in d if g[0][0]["gold"] != g[1][0]["gold"]]
    st = [g for g in d if g not in sw]
    assert len(sw) == 24 and len(st) == 8
    return [sum(good(g) for g in s) for s in (sw, st)]


def report():
    panel = "independent"
    rows = M[panel]
    choices = P[panel]
    assert len(rows) == 336 and sum(r["is_focus"] for r in rows) == 72
    req = grp(panel, choices["W"])
    assert len(req) == 72 and all(sum(r["is_focus"] for r, _, _ in g) == 1 for g in req)
    assert all(
        sorted(r["gold"] for r, _, _ in g if r["is_focus"])
        == ["clarify", "retrieve", "skip"]
        for g in grp(panel, choices["W"], "family")
    )
    assert len(grp(panel, choices["W"], "family")) == 24
    assert all(len(g) == 2 for g in grp("free", P["free"]["W"], "family"))
    methods = {}
    for a, v in choices.items():
        focus, anchor = [
            sum(
                x == r["gold"] and r["is_focus"] == t
                for x, r in zip(v, rows, strict=True)
            )
            for t in (True, False)
        ]
        ok, ef, ea, eb, triples, families = decomp(v)
        switch, stable = free(P["free"][a])
        methods[a] = dict(
            focus=focus,
            anchor=anchor,
            all_correct=ok,
            only_focus_failed=ef,
            only_anchor_failed=ea,
            both_failed=eb,
            focus_triples=triples,
            complete_families=families,
            switch_pairs=switch,
            invariant_pairs=stable,
            requests_correct={k: metric(k, P[k][a]) for k in P},
        )

    def cross(f, c):
        return metric(
            panel,
            [
                x if r["is_focus"] else y
                for x, y, r in zip(choices[f], choices[c], rows, strict=True)
            ],
        )

    mixed = {}
    for a, b in [("11task", "11both"), ("G", "W"), ("W", "DL"), ("11both", "W")]:
        mixed[a + "->" + b] = dict(
            base=cross(a, a),
            focus_replaced=cross(b, a),
            anchors_replaced=cross(a, b),
            both_replaced=cross(b, b),
        )
    ceilings = {}
    for k in P:
        groups = grp(k, P[k]["W"])

        def ideal(allow):
            return sum(all(ok or allow(r["gold"], x) for r, x, ok in g) for g in groups)

        ceilings[k] = dict(
            n=len(groups),
            base=metric(k, P[k]["W"]),
            add_clarify=ideal(lambda y, x: y == "clarify"),
            fix_excess_clarify=ideal(lambda y, x: x == "clarify"),
            fix_retrieve_skip=ideal(lambda y, x: "clarify" not in (y, x)),
            fix_all_clarify_errors=ideal(lambda y, x: "clarify" in (y, x)),
        )
    assert mixed["G->W"] == dict(
        base=26, focus_replaced=27, anchors_replaced=43, both_replaced=46
    )
    assert all(
        r["n"] >= r["fix_all_clarify_errors"] >= r["add_clarify"] >= r["base"]
        for r in ceilings.values()
    )
    return dict(sources=hashes, methods=methods, mixed=mixed, W_oracle=ceilings)


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
