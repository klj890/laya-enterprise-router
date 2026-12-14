"""Serial resident benchmarks. No gold information in timed decisions."""

import random
import sys
import resource
import os
import platform
from time import perf_counter
from datetime import datetime, timezone
import numpy as np
import torch
from r31_coverage import group, read, require, sha, save, lines, EV, ROOT, OUT, LABELS
from r32_vectors import model, CACHE, VALID, flatten
from r33_study import predict, restore, features, MODELS
from enterprise_router.long_task import plan_request
from independent_long_development import build_requests
from time_weight_language import schedule
from run_context_applicability import states
from validate_context_dispatch import query, history
from laya.common import serialize_state

DIR = EV / "r34-timing"
FINAL = EV / "r35-confirmation"
W_ARMS = ("eager", "lazy", "hybrid")
M_ARMS = ("double", "reuse", "bucket", "route")


def w_head():
    p = CACHE / "W.json"
    require(
        sha(p) == read(EV / "weight-language-2026-12-12/fit.json")["heads"],
        "W mismatch",
    )
    return {k: tuple(np.asarray(a) for a in v) for k, v in read(p).items()}


def inputs(part):
    if part == "dev":
        panels = read(OUT / "development.json")
        raw = {
            r["id"]: r["state"]
            for r in lines(ROOT / "data-v3/validation.jsonl")
            + lines(ROOT / "data-v3-long/validation.jsonl")
            + build_requests()
        }
    else:
        require(
            part == "validation"
            and sha(VALID) == read(FINAL / "lock.json")["validation"],
            "lock",
        )
        requests = lines(VALID)
        panels = {"validation": flatten(requests, part)}
        raw = {}
        for r in requests:
            qs = [t["q"] for t in r["tasks"]]
            q = (
                qs[0]
                if len(qs) == 1
                else "\n".join(f"{i}. {t}" for i, t in enumerate(qs, 1))
            )
            raw[r["id"]] = [
                dict(role="user", content=t) for t in (r["history"], q) if t
            ]
    work = []
    for name, rows in panels.items():
        if name not in ("short", "long", "independent", "validation"):
            continue
        for uid, g in group(rows, lambda r: r["request"]).items():
            work.append((uid, name, [(r["q"], r["h"]) for r in g], raw[uid]))
    return work


def split_input(state, tok, constant):
    plan = plan_request(state[-1]["content"], tok)
    if plan["status"] == "unsupported":
        return [], [], plan["reason"]
    if plan["path"] == "short":
        r = dict(state=state)
        return [(query(r), history(r, constant))], [], None
    pairs = []
    for t in plan["tasks"]:
        r = dict(
            state=state,
            projection_components=dict(task=t["text"], shared=t["shared_context"]),
        )
        pairs.append((query(r), history(r, constant)))
    return pairs, plan["tasks"], None


@torch.inference_mode()
def encode(agent, batch, stats):
    seq = [serialize_state(b["state"]) for b in batch]
    tokens = agent.tok(seq, padding=True, add_special_tokens=True, return_tensors="pt")
    n, width = tokens["input_ids"].shape
    stats.append([n, int(tokens["attention_mask"].sum()), n * width])
    require(width <= 256, "oversize")
    batch = tokens.to(agent.device)
    mask = batch["attention_mask"]
    hidden = agent.model.encoder(
        input_ids=batch["input_ids"], attention_mask=mask
    ).last_hidden_state
    pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
    return torch.nn.functional.normalize(pooled.float(), dim=-1).cpu().numpy()


def joint(head, key, pairs, mode, fn):
    # Explicitly repeat q for absent history in the reference arm.
    batch = []
    for q, h in pairs:
        batch.append(states(q))
        if h or mode == "double":
            batch.append(states(h, q) if h else states(q))
    if mode == "bucket" and len(batch) > 2:
        order = sorted(
            range(len(batch)), key=lambda i: len(serialize_state(batch[i]["state"]))
        )
        parts = [order]
        if len(order) >= 8 and len(
            serialize_state(batch[order[-1]]["state"])
        ) > 2 * len(serialize_state(batch[order[0]]["state"])):
            parts = [order[: len(order) // 2], order[len(order) // 2 :]]
        a = np.concatenate([fn([batch[i] for i in sub]) for sub in parts])[
            np.argsort(order)
        ]
    else:
        a = fn(batch)
    x = []
    it = iter(a)
    for q, h in pairs:
        v = next(it)
        x.append((v, next(it) if h or mode == "double" else v))
    z = features(
        torch.from_numpy(np.stack(x)),
        torch.tensor([float(bool(h)) for q, h in pairs]),
        key,
    )
    p = predict(head, z)
    return [
        (LABELS[i], bool(h))
        for i, (q, h) in zip(p[:, :3].argmax(1).tolist(), pairs, strict=True)
    ]


def run(part, arm, rep):
    require(arm in W_ARMS + M_ARMS and rep in range(3), "arm")
    path = (DIR if part == "dev" else FINAL) / f"{arm}-{rep}.json"
    require(not path.exists(), "do not overwrite")
    work = inputs(part)
    # The fixed lines are a train-derived part of the R29 projection.
    constant = set(
        read(EV / "context-dispatch-2026-12-12/results.json")["ignored_constant_lines"]
    )
    started = datetime.now(timezone.utc).isoformat()
    begin = perf_counter()
    agent = model()
    agent.model.encoder.eval()
    if arm in W_ARMS:
        key, head = "W", w_head()
    else:
        fit = read(MODELS / "fit.json")
        key = fit["winner"]
        require(sha(CACHE / (key + ".npz")) == fit["full"][key]["sha"], "head drift")
        head = restore(key)
    loaded = perf_counter() - begin

    def measure(item):
        uid, name, ref, state = item
        batches = []

        def fn(batch):
            return encode(agent, batch, batches)

        t = perf_counter()
        info = []
        reason = None
        if arm == "route":
            pairs, info, reason = split_input(state, agent.tok, constant)
        else:
            pairs = ref
        stage = perf_counter()
        ans = []
        if pairs:
            try:
                if key == "W":
                    kind = (
                        ("lazy" if len(pairs) == 8 else "eager")
                        if arm == "hybrid"
                        else arm
                    )
                    ans = schedule(head, fn, pairs, kind)
                else:
                    ans = joint(
                        head, key, pairs, "reuse" if arm == "route" else arm, fn
                    )
            except ValueError as exc:
                if str(exc) != "oversize":
                    raise
                reason = "oversize"
        merged = next(
            (k for k in ("retrieve", "clarify", "skip") if any(a == k for a, _ in ans)),
            "unsupported",
        )
        torch.mps.synchronize()
        end = perf_counter()
        return dict(
            id=uid,
            panel=name,
            n=len(ref),
            ms=(end - t) * 1000,
            project_ms=(stage - t) * 1000,
            actions=ans,
            merged=merged,
            batches=batches,
            driver=torch.mps.driver_allocated_memory(),
            reason=reason,
            aligned=pairs == ref,
            dependencies=[x["dependencies"] for x in info],
            spans=[x["source_span"] for x in info],
        )

    warm = [measure(x) for x in work[:5]]
    random.Random(3101 + rep).shuffle(work)
    hot = [measure(item) for item in work]
    extra = {}
    if arm == "route" and part == "dev":
        # Closed-loop clients, one FIFO device worker. Each completion admits one request.
        from collections import deque

        sample = work[:48]
        for c in [1, 4, 8]:
            queue = deque([perf_counter()] * c)
            records = []
            for i, item in enumerate(sample):
                arrived = queue.popleft()
                start = perf_counter()
                obs = measure(item)
                end = perf_counter()
                if i + c < len(sample):
                    queue.append(end)
                records.append(
                    dict(
                        id=item[0],
                        wait_ms=(start - arrived) * 1000,
                        total_ms=(end - arrived) * 1000,
                        service_ms=obs["ms"],
                        actions=obs["actions"],
                    )
                )
            extra[str(c)] = records
    save(
        path,
        dict(
            start=started,
            pid=os.getpid(),
            device="mps",
            hardware=platform.platform(),
            torch=str(torch.__version__),
            threads=torch.get_num_threads(),
            precision="FP32 encoder / " + ("FP64 W" if key == "W" else "FP32 readout"),
            code=sha(__file__),
            part=part,
            arm=arm,
            rep=rep,
            key=key,
            load_s=loaded,
            cold=warm[0],
            warm=warm[1:],
            hot=hot,
            concurrency=extra,
            rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )
    print(
        part,
        arm,
        rep,
        len(hot),
        round(sum(x["ms"] for x in hot) / 1000, 2),
        sum(not r["aligned"] for r in hot),
        flush=True,
    )


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]))
