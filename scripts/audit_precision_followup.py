"""Post-lock old-development sensitivity on Apple GPU. No confirmation inputs or refits."""

import sys
import random
import resource
from time import perf_counter
import numpy as np
import torch
from r31_coverage import group, read, save, require, sha, EV, LABELS
from r32_vectors import model, encode as cached_encode, load, CACHE
from r33_study import features, predict, restore, MODELS
from r34_benchmark import inputs, joint, encode, FINAL
from r35_score import score

DIR = EV / "precision-followup"


def evaluate(rows, x, head):
    ref = read(MODELS / "extended-predictions.json")
    require([r["id"] for r in rows] == ref["ids"], "row order")
    z = features(
        torch.from_numpy(x), torch.tensor([float(bool(r["h"])) for r in rows]), "M0"
    )
    p = predict(head, z)
    require(torch.isfinite(p).all(), "nonfinite probability")
    a = [LABELS[i] for i in p[:, :3].argmax(1).tolist()]
    b = ref["actions"]["M0"]
    stats = {}
    for name, v in group(range(len(rows)), lambda i: rows[i]["source"]).items():
        stats[name] = score(
            [rows[i] for i in v], [a[i] for i in v], [b[i] for i in v], p[v].tolist()
        )
        stats[name]["changed"] = sum(a[i] != b[i] for i in v)
    return dict(stats=stats, actions=a, probs=p.tolist(), ids=ref["ids"])


def sensitivity():
    rows, x = load("dev")
    head = restore("M0")
    require(
        not any(r["changed"] for r in evaluate(rows, x, head)["stats"].values()),
        "reference drift",
    )
    # Signed row-wise 8-bit weight storage, dequantized FP32 execution. No integer kernel claim.
    total = 0
    count = 0
    with torch.no_grad():
        for layer in head[2]:
            if not isinstance(layer, torch.nn.Linear):
                continue
            w = layer.weight
            scales = (w.abs().amax(1, keepdim=True) / 127).clamp_min(1e-12)
            codes = torch.round(w / scales).clamp(-127, 127).to(torch.int8)
            w.copy_(codes.float() * scales)
            total += codes.numel() + 4 * scales.numel()
            count += codes.numel()
    save(
        DIR / "rounding.json",
        dict(
            code=sha(__file__),
            matrix_values=count,
            storage_including_scales=total,
            **evaluate(rows, x, head),
        ),
    )


@torch.inference_mode()
def run(rep):
    require(rep in range(3), "repeat")
    require(
        sha(CACHE / "M0.npz") == read(MODELS / "fit.json")["full"]["M0"]["sha"],
        "head drift",
    )
    work = inputs("dev")
    path = DIR / f"fp16-{rep}.json"
    require(not path.exists(), "no overwrite")
    start = perf_counter()
    agent = model()
    encoder = agent.model.encoder
    encoder.half().eval()
    require(
        all(
            p.dtype == torch.float16 and p.device.type == "mps"
            for p in encoder.parameters()
        ),
        "dtype",
    )
    head = restore("M0")
    torch.mps.synchronize()
    load_s = perf_counter() - start

    def measure(item):
        uid, panel, pairs, _ = item
        batches = []
        t = perf_counter()
        ans = joint(
            head, "M0", pairs, "reuse", lambda batch: encode(agent, batch, batches)
        )
        torch.mps.synchronize()
        end = perf_counter()
        return dict(
            id=uid,
            panel=panel,
            n=len(pairs),
            ms=(end - t) * 1000,
            batches=batches,
            actions=ans,
            driver=torch.mps.driver_allocated_memory(),
        )

    warm = [measure(x) for x in work[:5]]
    random.Random(3101 + rep).shuffle(work)
    hot = [measure(x) for x in work]
    ref = read(EV / f"r34-timing/reuse-{rep}.json")["hot"]
    require([r["id"] for r in hot] == [r["id"] for r in ref], "order")
    record = dict(
        code=sha(__file__),
        source=sha(FINAL / "lock.json"),
        load_s=load_s,
        cold=warm[0],
        warm=warm[1:],
        hot=hot,
        precision="MPS FP16 encoder, FP32 normalization and CPU M0",
        encoder_bytes=sum(p.numel() * p.element_size() for p in encoder.parameters()),
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        drift=changed(hot, ref),
    )
    if rep == 0:
        rows, _ = load("dev")
        x, meta = cached_encode(agent, rows)
        require(np.isfinite(x).all(), "nonfinite embedding")
        record.update(encoding=meta, **evaluate(rows, x, head))
    save(path, record)
    print(
        rep, load_s, len(record["drift"]), sum(r["ms"] for r in hot) / 1000, flush=True
    )


def changed(hot, ref):
    require([r["id"] for r in hot] == [r["id"] for r in ref], "order")

    def canonical(r):
        return [tuple(pair) for pair in r["actions"]]

    return [
        r["id"] for r, b in zip(hot, ref, strict=True) if canonical(r) != canonical(b)
    ]


def summarize():
    from enterprise_router.protocol import nearest_rank_percentile as pct
    from r31_coverage import OUT

    data = read(OUT / "development.json")
    ids = {
        k: group(data[k], lambda r: r["request"])
        for k in ["short", "long", "independent"]
    }
    results = []
    for rep in range(3):
        p = DIR / f"fp16-{rep}.json"
        raw = read(p)
        ref = read(EV / f"r34-timing/reuse-{rep}.json")["hot"]
        hot = raw["hot"]
        require(
            len(hot) == 392
            and raw["code"] in (sha(DIR / "pre-correction.py.txt"), sha(__file__)),
            "unknown raw run",
        )
        diff = changed(hot, ref)
        quality = {}
        for name, gt in ids.items():
            mapping = {
                r["id"]: [i[0] for i in r["actions"]] for r in hot if r["panel"] == name
            }
            require(set(mapping) == set(gt), "incomplete")
            items = [t for rows in gt.values() for t in rows]
            actions = [a for k in gt for a in mapping[k]]
            old = {r["id"]: [i[0] for i in r["actions"]] for r in ref}
            quality[name] = score(items, actions, [a for k in gt for a in old[k]])
        results.append(
            dict(
                raw_sha=sha(p),
                drift=diff,
                quality=quality,
                driver=max(r["driver"] for r in hot),
                load_s=raw["load_s"],
                cold_ms=raw["cold"]["ms"],
                qps=len(hot) * 1000 / sum(r["ms"] for r in hot),
                p95={
                    n: pct([r["ms"] for r in hot if r["n"] == n], 0.95)
                    for n in (1, 2, 4, 8)
                },
            )
        )
        print(
            diff,
            results[-1]["p95"],
            results[-1]["qps"],
            results[-1]["driver"] / 2**30,
            quality["independent"]["requests"]["overall"],
        )
    save(
        DIR / "corrected.json",
        dict(
            code=sha(__file__),
            runs=results,
            erratum="Original drift compared tuple with list. Recomputed from original per-request observations.",
        ),
    )


if __name__ == "__main__":
    DIR.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    if sys.argv[1] == "summary":
        summarize()
    elif sys.argv[1] == "rounding":
        sensitivity()
    else:
        run(int(sys.argv[1]))
