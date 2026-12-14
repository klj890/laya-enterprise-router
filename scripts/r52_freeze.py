"""Freeze inputs and the prespecified latency subsample before scoring."""

from pathlib import Path
from r41_cases import EV, ROOT, sha, read, save, require, group
from r48_panels import OUT


def main():
    previous = read(EV / "r48/lock.json")
    require(all(sha(ROOT / p) == v for p, v in previous.items()), "train version drift")
    raw = read(OUT / "messages.json")
    data = read(OUT / "confirm.json")
    times = []
    for s, rows in data.items():
        seen = set()
        for _, pool in group(
            [r for r in rows if r["kind"] == "system"], lambda r: r["domain"]
        ).items():
            fam = list(dict.fromkeys(r["family"] for r in pool))
            for uid, g in group(pool, lambda r: r["rid"]).items():
                f = g[0]["family"]
                k = (f, len(g))
                if f not in fam[:2] or k in seen:
                    continue
                seen.add(k)
                times.append(
                    dict(
                        state=raw[uid],
                        id=uid,
                        n=len(g),
                        history=g[0]["h"],
                        questions=[r["q"] for r in g],
                    )
                )
    require(len(times) == 64, "timing")
    save(OUT / "timed.json", times)
    files = [
        "train.json",
        "confirm.json",
        "timed.json",
        "schema.json",
        "r48_assets.py",
        "r48_reader.py",
        "r49_heads.py",
        "r52_latency.py",
        "long_task.py",
        "r52_run.sh",
        "assets.json",
    ]
    for name in files:
        if name.startswith("r") and name.endswith((".sh", ".py")):
            require(sha(OUT / name) == sha(ROOT / "scripts" / name), name)
    entries = {n: sha(OUT / n) for n in files}
    (OUT / "code.sha256").write_text(
        "".join(v + "  " + k + "\n" for k, v in entries.items())
    )
    src = (
        [EV / "r52" / (s + ".jsonl") for s in data]
        + [ROOT / "scripts" / f"r52_{s.lower()}.py" for s in data]
        + [Path(__file__), EV / "r48/lock.json"]
    )
    save(
        EV / "r52/lock.json",
        dict(inputs=entries, sources={str(p.relative_to(ROOT)): sha(p) for p in src}),
    )
    print(" ".join(files))


if __name__ == "__main__":
    main()
