"""R153-155. Single-turn inputs and a locked development archive."""

from collections import Counter, defaultdict
import re
from r143_data import (
    ROOT,
    D as OLD,
    K as PRIOR,
    MAIN as PREVIOUS,
    PANELS,
    dev,
    train,
    collisions,
    norm,
    msg,
    read,
    write,
    sha,
    LABEL,
)
from r154_cache import D, K as K

__all__ = ["PREVIOUS", "PANELS", "LABEL", "K"]
AUTH = ("Ink", "Coral", "Orbit", "Vale")
DOM = ("交通", "文创", "零售", "办公")
TYPES = ("短句", "简称", "混写", "错字", "自由")
ARMS = [a + "-" + b for a in ("plain", "neg", "pos", "both") for b in ("smooth", "max")]
BASE = "R152"
MAIN = "both-max"


def fresh():
    for author in AUTH:
        counts = Counter()
        for i, line in enumerate((D / (author + ".txt")).read_text().splitlines(), 1):
            domain, kind, *rest = line.split("|")
            assert domain in DOM and kind in (*TYPES, "C", "U"), (author, i)
            counts[domain, kind] += 1
            group = f"{author}/{i}"
            key, why = "", ""
            if kind in TYPES:
                key, r, s = rest
                assert len(key) >= 2 and key in r and key in s, (author, i, key)
                assert kind != "短句" or max(len(r), len(s)) <= 22, (author, i)
                assert kind != "混写" or all(
                    re.search("[a-zA-Z]", q) and re.search("[一-龥]", q) for q in (r, s)
                ), (author, i)
                qs = [("R", r), ("S", s)]
            else:
                assert len(rest) == (2 if kind == "U" else 1)
                if kind == "U":
                    why = rest[1]
                qs = [(kind, rest[0])]
            for y, q in qs:
                assert q == q.strip() and q and (y == "U") == bool(why)
                yield dict(
                    group=group,
                    domain=domain,
                    author=author,
                    kind=kind,
                    key=key,
                    why=why,
                    state=msg("", q),
                    y=y,
                    source="U" if y == "U" else "new",
                    timed=counts[domain, kind] == 1 and kind != "U",
                )
        assert counts == Counter(
            {(d, k): 1 if k == "U" else 5 for d in DOM for k in (*TYPES, "C", "U")}
        ), author


def rows():
    return list(fresh()) + dev()


def groups(records):
    out = defaultdict(list)
    for i, r in enumerate(records):
        s = r["source"]
        if s in ("U", "unclear"):
            continue
        out[s].append(i)
        if s == "new":
            for key in (r["domain"], r["author"], r["kind"]):
                out[key].append(i)
            if r["kind"] != "C":
                out["RS"].append(i)
    return dict(out)


def audit():
    a = train()
    b = list(fresh())
    c = dev()
    assert len(b) == 896 and len(c) == 8240 and sum(r["timed"] for r in b) == 176
    for key in ["group", "conv"]:
        sets = [{r.get(key, r["group"]) for r in block} for block in [a, b, c]]
        assert sum(map(len, sets)) == len(set.union(*sets))
    assert not {norm(r["state"]) for r in a + c} & {norm(r["state"]) for r in b}
    last = {norm(z["state"][-1:]) for z in a}
    info = collisions(a + b + c)
    assert info["unique"] == len(a + b + c) and not info["conflicts"]
    return dict(
        all_visible=info,
        counts=Counter(r["y"] for r in b),
        timed=sum(r["timed"] for r in b),
        same_last_train=sum(norm(r["state"]) in last for r in b),
        human_labels=0,
        keys=len({r["key"] for r in b if r["key"]}),
    )


def lock():
    info = audit()
    paths = (
        [D / (a + ".txt") for a in AUTH]
        + [
            ROOT / ("docs/plans/" + p + ".md")
            for p in ("r153-authors", "r153-r162-positive")
        ]
        + [
            OLD / "lock.json",
            OLD / "fit.json",
            OLD / "scores.npz",
            OLD / "mining.npz",
            PRIOR / "models.npz",
            D / "cache.json",
        ]
        + [
            ROOT / f"scripts/{p}.py"
            for p in (
                "r153_inputs",
                "r154_cache",
                "r156_train",
                "r159_eval",
                "r146_fit",
                "r149_eval",
            )
        ]
    )
    paths += [ROOT / p for p in read(OLD / "lock.json")["hashes"]]
    assert not (D / "lock.json").exists()
    write(
        D / "lock.json",
        dict(info=info, hashes={str(f.relative_to(ROOT)): sha(f) for f in paths}),
    )


def verify():
    for p, digest in read(D / "lock.json")["hashes"].items():
        assert sha(ROOT / p) == digest, p


if __name__ == "__main__":
    lock()
