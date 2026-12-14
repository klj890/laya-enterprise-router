"""Joint lock, created before either confirmation source may be encoded."""

from datetime import datetime, timezone
from r41_cases import EV, ROOT, CACHE, read, save, require, sha, SEEDS
from r43_heads import stem
from r37_fit import CACHE as OLD

R = EV / "r46"
lock = R / "lock.json"


def verify():
    doc = read(lock)
    for path, d in doc["files"].items():
        require(sha(ROOT / path) == d, path)


def main():
    require(not lock.exists() and not any(R.glob("*vectors*")), "already started")
    for n in (41, 42):
        for path, d in read(EV / f"r{n}/lock.json").items():
            require(sha(ROOT / path) == d, path)
    candidates = {}
    for arm, k in [("LA", "L-A42"), ("SM", "S-M42")]:
        d = read(EV / "r44/dev-metrics.json")["metrics"][k]["panels"]
        panels = {
            w: [d["w" + w][j] for j in ("exact", "n", "ideal", "repairs")]
            for w in "1248"
        }
        require(
            all(t[2] < 0.8 * t[1] for t in panels.values()),
            "review potential reranking",
        )
        t, u = [read(EV / f"r45/{arm}-{m}-0.json") for m in ["eager", "reuse"]]
        require(
            t["order"] == u["order"] and len(t["hot"]) == len(u["hot"]) == 64,
            "unaligned",
        )
        delta = sum(
            a["actions"] != b["actions"]
            for a, b in zip(t["hot"], u["hot"], strict=True)
        )
        candidates[arm] = dict(
            dev=panels,
            changed=delta,
            mode="reuse",
            failed="F136 in all widths; fixed research contrast only",
            rerank=0,
            temperature=1,
        )
    files = list((ROOT / "scripts").glob("r4[1-6]_*.py")) + list(
        (ROOT / "docs/plans").glob("r41*.md")
    )
    for n in range(41, 47):
        files.extend(
            p
            for p in (EV / f"r{n}").glob("*")
            if p.is_file() and not p.name.startswith(".")
        )
    for k, v in read(EV / "r43/fit.json")["fits"].items():
        p = CACHE / (stem(k) + ".npz")
        require(sha(p) == v["sha"], k)
        files.append(p)
        if "oof_sha" in v:
            require(sha(EV / "r43" / (stem(k) + "-oof.npy")) == v["oof_sha"], k)
    for f in (
        "r31_coverage",
        "r32_vectors",
        "r34_benchmark",
        "r37_fit",
        "r36_study",
        "r33_study",
        "evidence_study",
        "run_context_applicability",
    ):
        files.append(ROOT / "scripts" / (f + ".py"))
    files.extend(OLD / f"C{z}.npz" for z in SEEDS)
    files.extend(
        [
            EV / "r37/fit.json",
            EV / "consumer-decisions-2026-12-12/laya.sha256",
            EV / "context-dispatch-2026-12-12/results.json",
        ]
    )
    for s in ("A", "B"):
        for suffix in (
            "-qc.json",
            "-review.json",
            "-agreement.json",
            "-requests.json",
            ".jsonl",
        ):
            require(R / (s + suffix) in files, s + suffix)
    save(
        lock,
        dict(
            utc=datetime.now(timezone.utc).isoformat(),
            files={str(f.relative_to(ROOT)): sha(f) for f in sorted(set(files))},
            candidates=candidates,
            primary="F-M42 vs F-A42 both",
            timing=["LA SM", "SM LA", "LA SM"],
            seeds=[4601, 4602, 4603],
            clusters="source/domain/axis sensitivity only; shared templates invalidate independence",
        ),
    )
    verify()
    print(sha(lock), candidates)


if __name__ == "__main__":
    main()
