"""Blind scoring. Reuse R132 archived scores for original rows only."""

import numpy as np
from time import perf_counter
from r133_input import K, D, MAIN, PREV, read, verify, sha, write, evaluation
from r137_fit import encode
from r107_models import (
    init,
    Reader,
    BASE,
    LABELS,
    apply_policy,
    load_deployment_policy,
    load_questions,
    encode_rows,
    raw_logits,
    state,
)
from r126_models import (
    clean,
    prior,
    prior_predict,
    weight,
    compute,
    apply,
    MAIN as PREVIOUS,
)
from r49_heads import combine
from laya.common import serialize_state


def heads():
    f = read(D / "fit.json")
    assert f["sha"] == sha(K / "models.npz") and f["lock"] == sha(D / "lock.json")
    with np.load(K / "models.npz") as z:
        return dict(z), f["bias"]


def old_model():
    return prior(), weight(PREVIOUS, read(PREV / "fit.json"))


def old_predict(reader, model, states):
    pairs = [
        ("\n".join(t["content"] for t in s[:-1]), s[-1]["content"]) for s in states
    ]
    x = reader.encode([state([clean(q, "scope")]) for h, q in pairs])[0]
    _, p, ev = prior_predict(model[0], pairs, x)
    extra, mask, _ = compute(pairs, ev, ["joint"])
    return combine(apply(model[1], p, ev, extra["joint"], mask))


def run3(reader, questions, policy, states):
    a = reader.agent
    rows = [dict(state=s, label=LABELS[0]) for s in states]
    items = encode_rows(a, questions, rows, a.cfg["max_len"], a.cfg["head_max_len"])
    assert not any(i["state_truncated"] for i in items)
    logits, _ = raw_logits(a, items, batch_size=4)
    applied = [
        LABELS.index(apply_policy(p, policy)) for p in logits.softmax(1).tolist()
    ]
    return logits.numpy(), np.eye(3)[applied]


def single(reader, head, states):
    x = reader.encode([serialize_state(s) for s in states])[0]
    return x @ head[:-1] + head[-1]


def main():
    verify()
    init()
    reader = Reader("B", "mps")
    hs, bias = heads()
    rows = evaluation()
    states = [r["state"] for r in rows]
    new = [r["state"] for r in rows if r["source"] != "r132"]
    assert states[:256] == new
    model = old_model()
    out = {}
    start = perf_counter()
    a = np.vstack(
        [old_predict(reader, model, new[i : i + 16]) for i in range(0, len(new), 16)]
    )
    with np.load(PREV / "scores.npz") as f:
        ix = [r["idx"] for r in rows if r["source"] == "r132"]
        out["R132"] = np.vstack([a, combine(f[PREVIOUS][ix])])
    t = perf_counter()
    questions = load_questions(BASE / "schema.json")
    policy = load_deployment_policy(BASE / "policy.json")
    assert not policy["enabled"]
    out["run3"], out["policy"] = run3(reader, questions, policy, new)
    end = perf_counter()
    x, n = encode(reader, states)
    finish = perf_counter()
    for k, w in hs.items():
        out[k] = x[k.split("-")[-1]] @ w[:-1] + w[-1]
    out["shift"] = out[MAIN] + [bias, 0, 0]
    assert all(np.isfinite(v).all() for v in out.values())
    np.savez(D / "scores.npz", **out)
    info = dict(
        unique=n,
        prior_256_s=t - start,
        run3_256_s=end - t,
        encoder_s=finish - end,
        rows={k: len(v) for k, v in out.items()},
        sha=sha(D / "scores.npz"),
        fit=sha(D / "fit.json"),
    )
    write(D / "infer.json", info)
    print(info)


if __name__ == "__main__":
    main()
