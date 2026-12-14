"""R27. Frozen local run-3 encoder, train-only readouts and unlabelled development scores."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from audit_decision_diagnostics import read_rows, load, OLD, sha, write, require, check_old
from enterprise_router.long_route import classify_states
from enterprise_router.runtime import load_agent, load_questions, LABELS
from replay_context_studies import ROOT, EVIDENCE
from validate_context_dispatch import examples, constant_lines, history
from validate_evidence_gate import material, EVAL, query, MODEL, check_overlap, panel_hash
from validate_frozen_encoder import embed, fit_readout
from validate_task_evidence_mask import fit_relevance_scores

PLAN = ROOT / "docs/plans/2026-12-12-context-applicability.md"
PRIOR = EVIDENCE / "object-isolation-2026-12-12"
LOCK = "a7eba71ada19819ac54523b5dbd4deda4a992d3cd8fd16d1d706865b4d57f4f8"


def verify():
    check_old()
    require(sha(PRIOR/"manifest.json") == LOCK, "Previous study drift")
    for path, digest in load(PRIOR/"manifest.json").items():
        require(sha(ROOT/path) == digest, path)
    manifest = load(OLD/"manifest.json")
    for name in ("laya.sha256", "laya-mps/predictions.jsonl", "laya-mps/run.json"):
        path = OLD/name
        require(sha(path) == manifest[str(path.relative_to(ROOT))], name)


def states(*texts):
    return dict(state=[dict(role="user", content=s) for s in texts])


def training(data, old, pairs, impact):
    context = examples()
    body = data["coverage"] + data["long_train"]
    constant = constant_lines(data["long_train"])
    check_overlap(context, body + [r for k in EVAL for r in data[k]])
    require(all(r["split"] == "train" for r in body+context), "Training sources")
    require(panel_hash(context) == old["context_sha256"], "Context changes")
    require(len(body) == 1122 and len(context) == 108 and len(impact) == 336 and impact.sum() == 72,
            "Training support")
    extra = pairs["crossed_train"]
    require(len(extra) == 144 and all(a[0] == b[0] and a[1] != b[1]
            for a,b in zip(extra[::2], extra[1::2], strict=True)), "Crossed pairs")
    labels = np.concatenate((impact, np.tile([True, False], len(extra)//2)))
    inputs = dict(Q=[states(query(r)) for r in body],
                  H=[states(history(r, constant)) for r in context],
                  T=[states(q) for q,h in pairs["relation"]],
                  J=[states(h,q) for q,h in pairs["relation"]+extra])
    return inputs, body, context, labels


def fit(agent, inputs, body, context, labels):
    x = {k:embed(agent, rows) for k,rows in inputs.items()}
    return (fit_readout(x["Q"],body), fit_readout(x["H"],context),
            fit_relevance_scores(x["T"],labels[:len(x["T"])]), fit_relevance_scores(x["J"],labels))


def score(agent, heads, pairs):
    qhead, hhead, thead, jhead = heads
    batch = [row for q,h in pairs for row in (states(q), states(h), states(h,q))]
    x = embed(agent, batch)
    q, h, t, j = qhead(x[::3]), hhead(x[1::3]), thead(x[::3]), jhead(x[2::3])
    require(all(np.isfinite(v).all() for v in (q,h,t,j)), "Invalid readout")
    return [dict(q=q[i].tolist(), h=h[i].tolist(), t=float(t[i]), j=float(j[i]), present=bool(pair[1]))
            for i,pair in enumerate(pairs)]


def run():
    verify()
    for line in (OLD/"laya.sha256").read_text().splitlines():
        digest, name = line.split()
        require(sha(ROOT/name) == digest, name)
    torch.set_num_threads(2)
    require(torch.backends.mps.is_available(), "Host MPS required")
    times = {}
    def timed(key, func, *args):
        start = perf_counter()
        value = func(*args)
        times[key] = perf_counter() - start
        return value
    print("Preparing locked train and development panels", flush=True)
    data, old, pairs, impact = timed("prepare",material)
    inputs, body, context, labels = training(data,old,pairs,impact)
    agent = timed("load", load_agent, MODEL, "mps")
    param = next(agent.model.encoder.parameters())
    require(param.device.type == "mps" and param.dtype == torch.float32, "Unexpected model")
    first = timed("cold_encoder",embed,agent,inputs["Q"][:1])
    print("Fitting four linear readouts", flush=True)
    heads = timed("fit_with_encoding",fit,agent,inputs,body,context,labels)
    rows = {}
    for k in (*EVAL,"crossed_dev","multi"):
        rows[k] = timed(k, score,agent,heads,pairs[k])
        if k in EVAL:
            for row, r in zip(rows[k],data[k],strict=True):
                row["id"] = r["id"]
        print(k,len(rows[k]),round(times[k],3),flush=True)
    selected = pairs["independent"]
    warm = [timed(f"warmup_{i}",score,agent,heads,[p])[0] for i,p in enumerate(selected[:5])]
    hot = []
    for pair in selected:
        start = perf_counter()
        result = score(agent,heads,[pair])[0]
        hot.append(dict(**result, seconds=perf_counter()-start))
    questions = load_questions(MODEL/"schema.json")
    smoke = data["independent"][:8]
    decisions, stats = classify_states(agent,questions,[r["state"] for r in smoke],None,1)
    raw = read_rows(OLD/"laya-mps/predictions.jsonl")
    previous = {m["id"]:raw[m["index"]]["choice"] for m in load(OLD/"local-labels.json")
                if m["panel"] == "independent"}
    require(stats["truncated_rows"] == 0 and len(decisions) == len(smoke) and
            all(d["action"] == previous[r["id"]] for r,d in zip(smoke,decisions)), "Native smoke drift")
    return dict(plan=sha(PLAN), runner=sha(__file__), prior=LOCK, device=str(param.device),
                encoder=str(param.dtype), ridge="CPU FP64", torch=torch.__version__, dim=first.shape[1],
                labels=list(LABELS), model=load(OLD/"laya-mps/run.json")["weights"],
                done=datetime.now(timezone.utc).isoformat(), times=times, smoke=decisions,
                fit_inputs={k:dict(rows=len(v),unique=len({str(x) for x in v}),sha256=panel_hash(v))
                            for k,v in inputs.items()},
                targets=panel_hash([[r["label"] for r in body],[r["label"] for r in context],labels.tolist()]),
                pairs={k:panel_hash(v) for k,v in pairs.items()}, scores=rows, warmup=warm, hot=hot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    require(not args.output.exists(),"Use fresh path")
    write(args.output,run())
