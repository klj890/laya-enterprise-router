"""Training-only continuation. No saved new model, no development decisions."""

import numpy as np
import torch
from torch.nn import functional as F
from r143_data import D, K, ARMS, train, verify, read, write, sha, LABEL
from r146_fit import weights, encode_states


def main():
    from r107_models import init, Reader

    verify()
    init()
    assert sha(K / "models.npz") == read(D / "fit.json")["sha"]
    rows = train()
    x = torch.tensor(
        encode_states(Reader("B", "mps"), [r["state"] for r in rows]),
        dtype=torch.double,
    )
    y = np.array([LABEL.index(r["y"]) for r in rows])
    src = np.array([r["kind"] == "v2" for r in rows])
    with np.load(D / "mining.npz") as data:
        m = data["-1"]
    with np.load(K / "models.npz") as data:
        models = dict(data)
    result = {}
    pos, neg = np.flatnonzero(y == 0), np.flatnonzero(y != 0)
    for k in ARMS:
        w = weights(k, y, src, m)
        sample = np.random.default_rng(146).choice(
            neg, (len(pos), 64), p=w[neg] / w[neg].sum()
        )
        w = torch.tensor(w)
        a = torch.tensor(models[k], requires_grad=True)
        opt = torch.optim.LBFGS(
            [a],
            max_iter=180,
            max_eval=270,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-8,
            tolerance_change=1e-10,
        )

        def logits():
            return x @ a[:-1] + a[-1]

        def objective():
            opt.zero_grad()
            z = logits()
            loss = (
                w @ F.cross_entropy(z, torch.tensor(y), reduction="none")
                + 0.00005 * a[:-1].square().sum()
            )
            if k.endswith("rank"):
                d = z[:, 0] - torch.logsumexp(z[:, 1:], dim=1)
                loss = (
                    loss
                    + 0.5
                    * (w[pos] @ F.softplus(d[sample] - d[pos, None]).mean(dim=1))
                    / w[pos].sum()
                )
            loss.backward()
            return loss

        before = objective().item()
        old = logits().detach()
        opt.step(objective)
        after = objective().item()
        ref = read(D / "optimization.json")["-1"][k]["evaluations"][-1][0]
        assert abs(ref - before) < 1e-5 and after <= before + 1e-8
        result[k] = dict(
            before=before,
            after=after,
            reference=ref,
            extra_steps=opt.state[a]["n_iter"],
            gradient=float(a.grad.abs().max()),
            changes=int((old.argmax(1) != logits().argmax(1)).sum()),
        )
    write(D / "continuation.json", result)
    print(
        max(r["before"] - r["after"] for r in result.values()),
        sum(r["changes"] for r in result.values()),
    )


if __name__ == "__main__":
    main()
