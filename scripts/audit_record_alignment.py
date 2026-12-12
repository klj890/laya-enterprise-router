"""Reconstruct R19 partitions, local selectors, four-cell contrasts and paired effects."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from audit_context_record import check, read, recount
from audit_long_studies import deltas, verify
from audit_three_way_reopening import decide, evaluate, LABELS, PROTOCOL
from replay_context_studies import EVIDENCE, compare, digest, write
from validate_short_evidence_binding import panel_hash


def selector(row, arm):
    n = len(row["names"])
    check(n == len(row["semantic"]) == len(row["lexical"]), "Missing sentence score")
    if not n:
        return [0]*3
    if not row["target"]:
        return [0,0,1]
    scores = dict(C=[1]*n, D=row["lexical"], E=row["semantic"], F=[-x for x in row["semantic"]])[arm]
    hit = any(set(names).intersection(row["target"]) and score == max(scores)
              for names, score in zip(row["names"],scores,strict=True))
    return [int(hit),int(not hit),0]


def verify_support(meta, support):
    folds = support["folds"]
    check(set(folds) == {"contexts","binding_train","coverage"}, "Fold keys")
    for k, slots in folds.items():
        owners = {}
        for r, slot in zip(meta[k],slots,strict=True):
            check(owners.setdefault(r["family"], slot) == slot, "Split family")
            if k == "binding_train":
                check(r["domain"] == support["domains"][slot], "Domain crossed")
        check(len(owners) == dict(contexts=42,binding_train=32,coverage=24)[k], "Missing family")
    check(Counter(folds["coverage"]) == {i:32 for i in range(6)}, "Template support")
    train = ("data-v3","long_train","binding_train","contexts","coverage")
    check(len(support["jobs"]) == 11, "Job count drift")
    ledger = Counter()
    for job, rec in support["jobs"].items():
        def held(k, i):
            if job == "all":
                return k not in train
            tag, fold = job.split("-")
            return k in folds and ((tag == "coverage") == (k == "coverage")) and folds[k][i] == int(fold)
        fit = [r for k in train for i,r in enumerate(meta[k]) if not held(k,i)]
        test = [r for k in rec["held"] for i,r in enumerate(meta[k]) if held(k,i)]
        ledger.update(r["id"] for r in test)
        for key in ("id","family","request"):
            check(not {r[key] for r in fit}.intersection(r[key] for r in test), "Leaked partition")
        seen = {(r["query"],r["history"]) for r in fit}
        check(not seen.intersection((r["query"],r["history"]) for r in test), "Pair overlap")
        check(len(fit) == rec["train"] and Counter(r["gold"] for r in fit) == rec["labels"], "Fit support")
        for tag, rows in (("fit",fit),("held",test)):
            check(panel_hash([r["id"] for r in rows]) == rec[tag+"_ids_sha256"], "Split ledger drift")
    expected = Counter(r["id"] for k in meta if k not in train[:2] for r in meta[k])
    check(ledger == expected and max(ledger.values()) == 1, "Missing or repeated held row")


def square(rows):
    cells = {(r["query"],r["history"]):r for r in rows if r["gold"] != "clarify"}
    qs, hs = [sorted({key[i] for key in cells}) for i in range(2)]
    check(len(rows) == 6 and len(cells) == 4 and len(qs) == len(hs) == 2, "Missing binding cell")
    a,b,c,d = [cells[q,h] for q in qs for h in hs]
    check(a["gold"] == d["gold"] and b["gold"] == c["gold"] and
          {a["gold"],b["gold"]} == {"skip","retrieve"}, "No crossed actions")
    return abs((a["gap"]-b["gap"])-(c["gap"]-d["gap"])), all(r["ok"] for r in cells.values())


def binding(rows):
    groups, by_note, residual = defaultdict(list), defaultdict(Counter), 0.
    for r in rows:
        groups[r["family"],r["distractor"]].append(r)
    check(len(groups) == 64, "Lost binding groups")
    for (_, note), group in groups.items():
        gap, success = square(group)
        residual = max(residual, gap)
        for tag in ("note" if note else "clean", ("note" if note else "clean")+
                    ("_alias" if group[0]["paraphrase"] else "_literal")):
            by_note[tag].update(groups=1,square=int(success),six=int(all(r["ok"] for r in group)),
                                items=sum(r["ok"] for r in group),
                                retrieve=sum(r["ok"] for r in group if r["gold"] == "retrieve"))
    return dict(max_abs_contrast=residual, strata=by_note)


def details(k, raw, meta, align):
    counts = recount(raw)
    groups, breakdown, records, order = defaultdict(list), defaultdict(Counter), [], defaultdict(list)
    for p,s,r,a in zip(raw["predictions"],raw["scores"],meta,align,strict=True):
        check((p["id"],p["gold_action"],p["request_id"],p["final_action"]) ==
              (r["id"],r["gold"],r["request"],decide(s)), "Prediction mismatch")
        ok = p["gold_action"] == p["final_action"]
        n = len(a["names"])
        tags = ["none" if not n else "single" if n == 1 else "multiple"]
        if k == "structured":
            tags += [r["case"], "alias" if r["paraphrase"] else "literal", "reverse" if r["reverse"] else "forward"]
            order[(r["family"],r["case"],r["paraphrase"],r["target"])].append((r["reverse"],p["final_action"],ok))
        if k == "contexts":
            tags.append(r["source"])
        if k in ("binding_train","binding"):
            tags.append("note" if r["distractor"] else "clean")
        for tag in tags:
            part = breakdown[tag]
            part.update(total=1, correct=int(ok))
            part[r["gold"]+"_n"] += 1
            part[r["gold"]+"_ok"] += ok
        groups[r["family"]].append(ok)
        records.append(dict(r,ok=ok,gap=s[0]-s[1]))
    out = dict(counts=counts, strata=breakdown, families=len(groups), families_all=sum(map(all,groups.values())))
    if k in ("binding_train","binding"):
        out.update(binding(records))
    if order:
        check(len(order)==960 and all(sorted(p[0] for p in group)==[0,1] for group in order.values()), "Order coverage")
        out["order"] = dict(pairs=len(order), changed=sum(l[1] != r[1] for l,r in order.values()),
                            both=sum(l[2] and r[2] for l,r in order.values()))
    return out


def audit():
    x, run = verify("record-alignment","")
    y, repeat = verify("record-alignment","-repeat")
    n = compare(x,y)
    check(x["labels"] == LABELS and set(x["results"]) == set("ABCDEF") and n==24156, "Scope mismatch")
    for key, sha in x["sources"].items():
        check(digest(EVIDENCE/(key+".json")) == sha, "Historical source changed")
    verify_support(x["metadata"],x["support"])
    support = {}
    for k, logs in x["alignment"].items():
        check(len(logs) == len(x["metadata"][k]), "Missing selection")
        for log in logs:
            check(all(selector(log,a) == log["z"][a] for a in "CDEF"), "Selection drift")
        support[k] = dict(total=len(logs),marked=sum(bool(s["names"]) for s in logs),
                          multiple=sum(len(s["names"])>1 for s in logs),
                          EF_change=sum(s["z"]["E"]!=s["z"]["F"] for s in logs),
                          CE_change=sum(s["z"]["E"]!=s["z"]["C"] for s in logs))
    tables, effects, failures = {}, {}, {}
    for arm, panels in x["results"].items():
        tables[arm] = {k:details(k,raw,x["metadata"][k],x["alignment"][k]) for k,raw in panels.items()}
        failures[arm] = {k:evaluate(panels[k]["predictions"],read(PROTOCOL)["thresholds"])["failed"]
                         for k in ("short","long","independent")}
        if arm == "A":
            for k in ("binding","binding_train"):
                info = tables[arm][k]
                check(info["max_abs_contrast"] < 1e-8 and info["counts"]["correct"] <= 320 and
                      all(part["square"]==0 for part in info["strata"].values()), "F55 violation")
        if arm != "E":
            effects[arm+"_to_E"] = {k:deltas(score,x["results"]["E"][k]) for k,score in panels.items()}
    criteria = {k:tables["E"][k]["strata"]["note"]["square"]>tables["C"][k]["strata"]["note"]["square"]
                for k in ("binding_train","binding")}
    for case in ("near","missing"):
        criteria[case] = (tables["E"]["structured"]["strata"][case]["retrieve_ok"] >=
                          tables["C"]["structured"]["strata"][case]["retrieve_ok"])
    return dict(code=digest(Path(__file__)), original=run["result_sha256"], repeat=repeat["result_sha256"],
                records=n,support=support,tables=tables,effects=effects,failed_gates=failures,criteria=criteria,
                meets_comparison=all(criteria.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    report = audit()
    write(args.output,report)
    print(report["records"],report["criteria"])
