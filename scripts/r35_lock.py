"""Lock all inputs, decisions and benchmark route before confirmation."""

from r31_coverage import ROOT, EV, OUT, read, save, sha, require
from r32_vectors import CONTROL, TRAIN, VALID, CACHE, OLD
from r32_public import FILE
from datetime import datetime, timezone
import platform

MODELS = EV / "r33-models"
DIR = EV / "r34-timing"
FINAL = EV / "r35-confirmation"


def main():
    require(not (FINAL / "lock.json").exists(), "already locked")
    require(not (FINAL / "predictions.json").exists(), "predictions already exist")
    fit = read(MODELS / "fit.json")
    require(fit["winner"] == "M0", "review planned deployment-independent ranking")
    quality = read(CONTROL / "quality.json")
    for p in [TRAIN, VALID]:
        require(quality["sha"][p.name + p.parent.name] == sha(p), "partition drift")
    require(
        sha(VALID)
        == "894dbd5ac2b02ddd44163e349d563ce0198f476ae46024148ad33e0369a9e655",
        "blind freeze",
    )
    require(read(CONTROL / "public.json")["sha"] == sha(FILE), "public data drift")
    require(read(DIR / "M.json")["reuse"]["drift"] == 0, "action drift")
    bounds = {}
    for k in ("long", "independent"):
        v = read(MODELS / "extended-development.json")[k]
        bounds[k] = {a: t["bound"]["min_first_pass_net_gain"] for a, t in v.items()}
        require(
            all(n > 0 for n in bounds[k].values()),
            "fallback feasibility requires review",
        )
    paths = [
        TRAIN,
        VALID,
        VALID.with_name("manifest.json"),
        CACHE / "W.json",
        ROOT / "reports/evaluation-protocol-v3.json",
        CONTROL / "quality.json",
        CONTROL / "public.json",
        CONTROL / "fit.json",
        CONTROL / "oof.npz",
        DIR / "W.json",
        DIR / "M.json",
        OUT / "development.json",
        OUT / "inventory.json",
        OUT / "train.json",
        MODELS / "fit.json",
        MODELS / "transfer.json",
        MODELS / "oof.npz",
        MODELS / "extended-predictions.json",
        MODELS / "extended-development.json",
        ROOT / "checkpoints/run-3/policy.json",
    ]
    for name in (
        "r31-r35-execution",
        "r32-fit-addendum",
        "r35-lock",
        "2026-12-12-accuracy-latency",
    ):
        paths.append(ROOT / "docs/plans" / (name + ".md"))
    for file in ("fit", "transfer"):
        for name, m in read(MODELS / (file + ".json"))["full"].items():
            p = CACHE / (name + ".npz")
            require(sha(p) == m["sha"], "changed head")
            paths.append(p)
    for line in (OLD / "laya.sha256").read_text().splitlines():
        d, name = line.split()
        require(sha(ROOT / name) == d, name)
        paths.append(ROOT / name)
    paths.extend(sorted((ROOT / "scripts").glob("r3[1-5]_*.py")))
    paths.extend(
        ROOT / "scripts" / p
        for p in (
            "plan_accuracy_latency.py",
            "weight_language.py",
            "time_weight_language.py",
            "validate_frozen_encoder.py",
            "validate_context_dispatch.py",
        )
    )
    paths.extend(
        ROOT / "src/enterprise_router" / p
        for p in ("long_task.py", "long_route.py", "runtime.py")
    )
    save(
        FINAL / "lock.json",
        dict(
            recorded_utc=datetime.now(timezone.utc).isoformat(),
            platform=platform.platform(),
            winner=fit["winner"],
            schedules=["reuse", "route"],
            seeds=[3101, 3102, 3103],
            validation=sha(VALID),
            public=sha(FILE),
            device="mps",
            encoder="run-3 FP32",
            labels=fit["order"],
            min_net_gain=bounds,
            secondary="disabled by P1",
            files={str(p.relative_to(ROOT)): sha(p) for p in paths},
        ),
    )


if __name__ == "__main__":
    main()
