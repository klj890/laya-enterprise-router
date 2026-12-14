"""Shared R26 diagnostics. The only reference labels are read on the local host."""
from collections import Counter, defaultdict

from run_consumer_decisions import require


def decision(obj, rules):
    return "clarify" if obj is None else ("skip" if rules[obj] else "retrieve")


def score(rows):
    family = defaultdict(list)
    core = defaultdict(list)
    pairs = defaultdict(dict)
    variants,confusion=Counter(),Counter()
    for r in rows:
        f,v=r["family"],r["variant"]
        correct=r["gold"]==r["action"]
        family[f].append(correct)
        variants[v]+=int(correct)
        confusion[r["gold"]+"_"+r["action"]]+=1
        if "_rule_" in v:
            side=0 if v.startswith("first_") else 1
            core[f].append(correct)
            pairs[f,r["target"]][side]=r["object"]
    require(len(rows)==64 and len(family)==len(core)==8 and len(pairs)==16
            and all(len(g)==8 for g in family.values()) and all(len(g)==4 for g in core.values())
            and all(set(v)=={0,1} for v in pairs.values()),"N support drift")
    return dict(total=len(rows),objects=sum(r["target"]==r["object"] for r in rows),
                explicit=sum(r["target"] is not None and r["target"]==r["object"] for r in rows),
                unknown=sum(r["target"] is None and r["object"] is None for r in rows),
                rules=sum(sum(a==b for a,b in zip(r["valid"],r["rules"],strict=True)) for r in rows),
                changed=sum(p[0]!=p[1] for p in pairs.values()),
                follows_rule=sum(p[0]==0 and p[1]==1 for p in pairs.values()),
                fixed_correct=sum(p[0]==p[1]==target for (_,target),p in pairs.items()),
                aligned=sum(p[target]==target for (_,target),p in pairs.items()),
                conflict=sum(p[1-target]==target for (_,target),p in pairs.items()),
                actions=sum(variants.values()),core=sum(all(a) for a in core.values()),
                whole=sum(all(a) for a in family.values()),variant=variants,confusion=confusion)


def truth(case, obj, rules):
    require(len(rules)==2 and obj in (None,0,1),"Unexpected prediction")
    return dict(id=case["id"],family=case["family"],variant=case["variant"],target=case["current"],
                valid=[j in case["valid"] for j in range(2)],gold=case["label"],
                object=obj,rules=rules,action=decision(obj,rules))

