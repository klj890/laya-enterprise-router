"""Create label-free, randomly ordered material for a second reading."""

from collections import Counter
import random
import sys
import json
from r41_cases import CACHE, requests, require, digest, read, save, DIR, lines


def blind(s):
    rng = random.Random("review-" + s)
    groups = []
    for r in requests(s):
        k = r["kind"]
        if k == "quad" and r["col"] == 2:
            continue
        if k not in ("quad", "system", "pressure", "recover", "sham", "multi"):
            continue
        if k == "system" and len(r["tasks"]) != 8:
            continue
        idx = list(range(len(r["tasks"])))
        if k in ("sham", "recover", "multi"):
            # Get only the tasks whose context changed in the diagnostic.
            blk = next(b for b in source_blocks if b["family"] == r["family"])
            idx = [
                i
                for i, t in enumerate(r["tasks"])
                if any(
                    u["q"] == t["q"] and u["factor"] == "ambiguous"
                    for u in blk["tasks"]
                )
            ]
        if s == "train" and k != "quad" and k != "pressure" and k != "system":
            continue
        groups.append((r, idx))
    rng.shuffle(groups)
    samples = []
    key = []
    for j, (r, ix) in enumerate(groups):
        qs = [r["tasks"][i]["q"] for i in ix]
        samples.append([j, r["frags"], qs])
        key.append([r["id"], ix])
    (CACHE / (s + "-blind.jsonl")).write_text(
        "".join(
            json.dumps(v, ensure_ascii=False, separators=(",", ":")) + "\n"
            for v in samples
        )
    )
    save(DIR[s] / (s + "-review-key.json"), key)
    print(s, len(samples), sum(len(v[2]) for v in samples))


def score(s):
    key = read(DIR[s] / (s + "-review-key.json"))
    labels = read(DIR[s] / (s + "-review.json"))
    req = {r["id"]: r for r in requests(s)}
    results = Counter()
    disagreements = []
    n = 0
    for j, (uid, ix) in enumerate(key):
        row = req[uid]
        code = labels[str(j)]
        require(len(code) == len(ix), "review shape")
        for ch, i in zip(code, ix, strict=True):
            actual = row["tasks"][i]["execution"]
            prediction = dict(
                R="retrieve", D="direct", T="live_tool", C="clarify", U="uncertain"
            )[ch]
            results[actual + ">" + prediction] += 1
            n += 1
            if actual != prediction:
                disagreements.append([uid, i, actual, prediction])
    save(
        DIR[s] / (s + "-agreement.json"),
        dict(
            n=n,
            confusion=results,
            disagreements=disagreements,
            rate=1 - len(disagreements) / n,
            review=digest(labels),
        ),
    )
    print(s, n, len(disagreements))


if __name__ == "__main__":
    for s in sys.argv[2:]:
        source_blocks = lines(DIR[s] / (s + ".jsonl"))
        (blind if sys.argv[1] == "pack" else score)(s)
