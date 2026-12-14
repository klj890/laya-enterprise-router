"""Offline Laya compatibility assay; only v3 validation is loaded."""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from enterprise_router.runtime import (
    load_agent,
    load_questions,
    encode_rows,
    raw_logits,
    probabilities,
    LABELS,
)

D = Path("reports/evidence/r47")
P = Path("checkpoints/run-3")


def run():
    ver = version("laya")
    assert ver in ("0.3.21", "0.6.0")
    torch.set_num_threads(2)
    rows = [
        json.loads(v) for v in Path("data-v3/validation.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 240 and all(t["split"] == "validation" for t in rows)
    qs = load_questions(P / "schema.json")
    temp = json.loads((P / "rl_agent_config.json").read_text())["temperature"][0]
    t = perf_counter()
    model = load_agent(P, "mps")
    torch.mps.synchronize()
    load = perf_counter() - t

    def infer(rs):
        start = perf_counter()
        items = encode_rows(model, qs, rs, 256, 128)
        z, _ = raw_logits(model, items, batch_size=8)
        p = probabilities(z, temp)
        return items, z.tolist(), p.tolist(), (perf_counter() - start) * 1000

    first = infer(rows[:1])[-1]
    for row in rows[1:5]:
        infer([row])
    items, z, p, ms = infer(rows)
    ids = [[list(map(int, r["ids"])), list(map(int, r["markers"]))] for r in items]
    acts = [LABELS[i] for i in np.argmax(p, axis=1)]
    out = dict(
        version=ver,
        device=str(model.device),
        precision=str(next(model.model.parameters()).dtype),
        load_s=load,
        first_ms=first,
        hot_batch8_ms=ms,
        qps=len(p) * 1000 / ms,
        ids_sha=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        truncated=[r["state_truncated"] for r in items],
        logits=z,
        p=p,
        actions=acts,
        correct=sum(a == r["label"] for a, r in zip(acts, rows, strict=True)),
    )
    if ver == "0.6.0":
        old = json.loads((D / "0.3.21.json").read_text())
        out["delta"] = dict(
            same_input=old["ids_sha"] == out["ids_sha"],
            trunc_changes=sum(
                x != y for x, y in zip(old["truncated"], out["truncated"])
            ),
            action_changes=sum(x != y for x, y in zip(old["actions"], acts)),
            max_probability=float(abs(np.array(old["p"]) - p).max()),
            max_logit=float(abs(np.array(old["logits"]) - z).max()),
        )
    with (D / (ver + ".json")).open("x") as f:
        json.dump(out, f, ensure_ascii=False)
    print({k: v for k, v in out.items() if not isinstance(v, list)})


if __name__ == "__main__":
    run()
