"""Predict with locked heads and record collisions before scoring."""

import numpy as np
import torch
from r113_data import D, K, TAGS, read, sha, write, verify
from r117_fit import matrix, load_head, predict, MODES


def main():
    torch.set_num_threads(2)
    verify("eval")
    fit = read(D / "fit.json")
    assert fit["design"] == sha(D / "design.json")
    assert sha(K / "eval.npz") == read(D / "eval-encode.json")["sha"]
    with np.load(K / "eval.npz", allow_pickle=False) as f:
        data = dict(f)
    output = {"R92": data["p"]}
    comparison = {}
    for mode in MODES:
        p, x = matrix(data, mode)
        comparison[mode] = {}
        for k in fit["models"]:
            if k.split("-")[0] != mode:
                continue
            out = predict(load_head(k, fit), p, x)
            assert np.isfinite(out).all() and np.allclose(out.sum(1), 1)
            output[k] = out
        for desc in "good/revoke revoke/restore both/pick pick/cancel cancel/again choose/switch good/field good/other".split():
            left, right = [TAGS.index(tag) for tag in desc.split("/")]
            # Within each pair the cleaned q is fixed. Compare identical history inputs.
            a = data["legacy"][:4176]
            if mode != "legacy":
                a = np.column_stack([a, data[mode][:4176]])
            equal = (a[left::29] == a[right::29]).all(1)
            comparison[mode][desc] = np.flatnonzero(equal).tolist()
            for k, o in output.items():
                if k.startswith(mode):
                    assert np.allclose(
                        o[left:4176:29][equal], o[right:4176:29][equal], atol=1e-5
                    )
    assert len(output) == 37
    np.savez_compressed(D / "scores.npz", **output)
    write(
        D / "infer.json",
        dict(
            lock=sha(D / "lock.json"),
            encode=sha(D / "eval-encode.json"),
            outputs=sha(D / "scores.npz"),
            arms=len(output),
            rows=len(p),
            collisions=comparison,
        ),
    )


if __name__ == "__main__":
    main()
