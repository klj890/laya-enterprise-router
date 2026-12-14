"""Run all locked readouts on identical visible states, once per call."""

from time import perf_counter
import numpy as np
from r143_data import D, K, OLD, BASE, MAIN, dev, verify, sha, read, write
from r146_fit import encode_states
from r138_eval import (
    init,
    Reader,
    heads,
    old_model,
    old_predict,
    run3,
    load_questions,
    load_deployment_policy,
    BASE as RUN3,
)


def load():
    meta = read(D / "fit.json")
    assert meta["sha"] == sha(K / "models.npz") and meta["lock"] == sha(D / "lock.json")
    with np.load(K / "models.npz") as z:
        w = dict(z)
    for k, h in list(w.items()):
        w[k + "-zero"] = h.copy()
        h[-1, 0] += meta["selected"][k]["bias"]
    prior = heads()[0]
    w[BASE] = prior["equal-full"]
    w["V2"] = prior["v2-full"]
    return w


def forward(reader, h, states):
    x = encode_states(reader, states)
    return x @ h[:-1] + h[-1]


def main():
    verify()
    init()
    reader = Reader("B", "mps")
    rows = dev()
    states = [r["state"] for r in rows]
    new = states[:192]
    w = load()
    t = perf_counter()
    model = old_model()
    out = {
        "R132": np.vstack(
            [old_predict(reader, model, new[i : i + 16]) for i in range(0, 192, 16)]
        )
    }
    policy = load_deployment_policy(RUN3 / "policy.json")
    assert not policy["enabled"]
    out["run3"], out["policy"] = run3(
        reader, load_questions(RUN3 / "schema.json"), policy, new
    )
    b = perf_counter()
    x = encode_states(reader, states)
    c = perf_counter()
    for k, h in w.items():
        out[k] = x @ h[:-1] + h[-1]
    out["no_history"] = forward(reader, w[MAIN], [s[-1:] for s in new])
    prev = [r["prev"] for r in rows if "prev" in r]
    drift = {}
    with np.load(OLD / "scores.npz") as z:
        for k, j in ((BASE, "equal-full"), ("V2", "v2-full")):
            old = z[j][prev]
            now = out[k][192 : 192 + len(prev)]
            drift[k] = dict(
                n=len(prev),
                different=int((old.argmax(1) != now.argmax(1)).sum()),
                max_abs=float(abs(old - now).max()),
            )
    assert all(np.isfinite(v).all() for v in out.values())
    np.savez(D / "scores.npz", **out)
    meta = dict(
        rows={k: len(v) for k, v in out.items()},
        drift=drift,
        secondary_s=b - t,
        encoder_s=c - b,
        readout_and_ablation_s=perf_counter() - c,
        fit=sha(D / "fit.json"),
        sha=sha(D / "scores.npz"),
    )
    write(D / "infer.json", meta)
    print(meta)


if __name__ == "__main__":
    main()
