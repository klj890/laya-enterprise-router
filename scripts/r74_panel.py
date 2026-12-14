"""Independent confirmation families. Blind review sees text only."""

import gzip
import json
import random
import sys
from collections import Counter
from r73_train import D, K, ROOT, W, QUESTIONS, STATES, CUE, read, write
from r64_panel import load as previous, pack, sha, norm, DOMAINS

SOURCES = ("Pine", "Reef")


def authors():
    for s in SOURCES:
        data = [
            json.loads(line) for line in (D / (s + ".jsonl")).read_text().splitlines()
        ]
        assert Counter(f["domain"] for f in data) == {d: 6 for d in DOMAINS}
        for i, f in enumerate(data):
            for j, k in enumerate(QUESTIONS):
                assert bool(CUE.search(f[k])) == bool(j % 2)
            assert all(x.strip() and "\n" not in x for x in f.values())
            yield dict(f, source=s, family=f"{s}-{i:02}")


def blind():
    rng = random.Random(7409)
    data = list(authors())
    rng.shuffle(data)
    packet = []
    answer = []
    for i, f in enumerate(data):
        q = list(QUESTIONS)
        h = list(STATES)
        rng.shuffle(q)
        rng.shuffle(h)
        packet.append([i, [f[x] for x in q], [f[x] for x in h]])
        answer.append((f["family"], q, h))
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in packet), answer


def build():
    out = []
    timed = []
    qs = set()
    hs = set()
    for f in authors():
        for key in (*QUESTIONS, "mixed"):
            q = f[key]
            assert norm(q) not in qs
            qs.add(norm(q))
            for k in (*STATES, "other", "index"):
                h = f[k] if k != "index" else f["mention"] + "\n" + f["valid"]
                y = (
                    "live_tool"
                    if key.startswith("l")
                    else "direct"
                    if k in ("valid", "index")
                    else "retrieve"
                )
                uid = f["family"] + "/" + key + "/" + k
                out.append(
                    dict(
                        id=uid,
                        rid=uid,
                        family=f["family"],
                        domain=f["domain"],
                        source=f["source"],
                        q=q,
                        h=h,
                        style=key,
                        kind=k,
                        execution=y,
                    )
                )
                if key != "mixed" and k == "mention":
                    timed.append(
                        dict(
                            id=uid,
                            n=1,
                            h=h,
                            qs=[q],
                            state=[dict(role="user", content=s) for s in (h, q)],
                        )
                    )
        for k in (*STATES, "other"):
            assert norm(f[k]) not in hs
            hs.add(norm(f[k]))
    old = previous()
    prior = [r for data in old.values() for r in data] + read(W / "train.json")["train"]
    for f in read(D / "train.json"):
        prior.extend(dict(q=f[q], h=f[h]) for q in QUESTIONS for h in STATES)
    assert not qs.intersection(norm(r["q"]) for r in prior)
    assert not hs.intersection(norm(r["h"]) for r in prior)
    assert len(timed) == 192 and len(out) == 1440
    timed.extend(r for r in read(D.parent / "r72/timed.json") if r["n"] > 1)
    write(D / "timed.json", timed)
    (D / "inputs.json.gz").write_bytes(pack(out))
    write(
        D / "audit.json",
        dict(
            distinct_q=len(qs),
            distinct_h=len(hs),
            prior_rows=len(prior),
            exact_q=0,
            exact_h=0,
            labels=Counter(r["execution"] for r in out),
        ),
    )


def load():
    return dict(
        primary=json.loads(gzip.decompress((D / "inputs.json.gz").read_bytes())),
        **previous(),
    )


def review():
    text, answer = blind()
    assert text == (K / "blind.jsonl").read_text()
    result = read(D / "second.json")
    assert len(result) == 48
    disputes = []
    for i, (family, q, h) in enumerate(answer):
        pred = result[str(i)]
        assert len(pred) == 4
        for j, u in enumerate(q):
            assert len(pred[j]) == 4 and set(pred[j]) <= set("RDTUC")
            for t, v in enumerate(h):
                y = "T" if u.startswith("l") else "D" if v == "valid" else "R"
                if pred[j][t] != y:
                    disputes.append([family, u, v, pred[j][t], y])
    write(
        D / "review.json", dict(n=768, disputes=disputes, packet=sha(K / "blind.jsonl"))
    )


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        build()
        (K / "blind.jsonl").write_text(blind()[0])
    elif sys.argv[1] == "seal":
        review()
        files = [
            D / n
            for n in (
                "Pine.jsonl",
                "Reef.jsonl",
                "inputs.json.gz",
                "audit.json",
                "timed.json",
                "second.json",
                "review.json",
                "fit.json",
                "design.json",
            )
        ]
        write(D / "lock.json", {str(p.relative_to(ROOT)): sha(p) for p in files})
    else:
        raise ValueError()
