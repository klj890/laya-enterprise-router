"""R159. Serialize actual messages, never labels or pair metadata."""

from time import perf_counter
import numpy as np
from r153_inputs import D, K, BASE, OLD, PREVIOUS, fresh, verify, sha, read, write
from r149_eval import (
    init,
    Reader,
    load as historical,
    load_questions,
    load_deployment_policy,
    RUN3,
    run3,
)
from r146_fit import encode_states


def load():
    f = read(D / "fit.json")
    assert f["sha"] == sha(K / "models.npz") and f["lock"] == sha(D / "lock.json")
    with np.load(K / "models.npz") as bank:
        models = dict(bank)
    for k, h in list(models.items()):
        models[k + "-zero"] = h.copy()
        h[-1, 0] += f["selected"][k]["bias"]
    old = historical()
    models.update(R152=old[PREVIOUS], R142=old["R142"], V2=old["V2"])
    return models


def main():
    verify()
    init()
    reader = Reader("B", "mps")
    models = load()
    states = [r["state"] for r in fresh()]
    t = perf_counter()
    current = encode_states(reader, states)
    b = perf_counter()
    cache = read(D / "cache.json")
    assert (
        sha(K / "previous.npy") == cache["sha"]
        and sha(OLD / "lock.json") == cache["prior"]
    )
    x = np.vstack([current, np.load(K / "previous.npy")])
    z = {k: x @ h[:-1] + h[-1] for k, h in models.items()}
    drift = {}
    with np.load(OLD / "scores.npz") as prior:
        for k, j in ((BASE, PREVIOUS), ("R142", "R142"), ("V2", "V2")):
            a = z[k][len(current) :]
            v = prior[j]
            drift[k] = int((a.argmax(1) != v.argmax(1)).sum())
    c = perf_counter()
    policy = load_deployment_policy(RUN3 / "policy.json")
    assert not policy["enabled"]
    z["run3"], z["policy"] = run3(
        reader, load_questions(RUN3 / "schema.json"), policy, states
    )
    end = perf_counter()
    assert all(np.isfinite(a).all() for a in z.values())
    np.savez(D / "scores.npz", **z)
    out = dict(
        encode_s=b - t,
        heads_and_cache_s=c - b,
        run3_s=end - c,
        drift=drift,
        refit_diff=int((z["neg-smooth"].argmax(1) != z[BASE].argmax(1)).sum()),
        refit_max=float(abs(z["neg-smooth"] - z[BASE]).max()),
        rows={k: len(v) for k, v in z.items()},
        fit=sha(D / "fit.json"),
        sha=sha(D / "scores.npz"),
    )
    write(D / "infer.json", out)
    print(out)


if __name__ == "__main__":
    main()
