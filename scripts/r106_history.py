"""Separate binary probes. Fit only on the historical Fit* training families."""

import zlib
import numpy as np
from r103_unified import D, read, write, verify, load, sha
from r87_features import features, IDENT
from r31_coverage import norm


def reps(q, h, tail):
    base = features(q, h, "scope")
    assert len(base) == 77
    if not tail:
        return base
    s = norm(h.splitlines()[-1])
    x = np.zeros(512)
    for n in range(1, 4):
        for i in range(len(s) - n + 1):
            x[zlib.crc32(s[i : i + n].encode()) % 512] += 1
    return [*base, *(x / max(1, np.linalg.norm(x)))]


def train_rows(task):
    rows = read(D.parent / "r102/extra.json")["arms"]["natural-cross"]
    out = [[], [], []]
    for r in rows:
        if not r["rid"].endswith("/s0/valid/0" if task == "revoke" else "/ref/two/0"):
            continue
        assert r["family"].startswith("Fit")
        code = IDENT.search(r["h"])[0]
        pairs = (
            [
                ("补充通知：上面的规定仍然有效。", "补充通知：上面的规定已经失效。"),
                (f"{code} 的这条规则继续适用。", f"{code} 的这条规则现已作废。"),
                ("刚核过，照上面那句话办。", "刚核过，别用上面那句话，已经撤回了。"),
            ]
            if task == "revoke"
            else [
                (f"更正，我还没选定{code}。", f"更正，我已经选定{code}。"),
                (
                    f"两项仍在考虑，{code}也在其中，尚未决定。",
                    f"两项里我只问{code}，另一项不用看。",
                ),
                ("这俩我还没挑好。", f"就看{code}吧。"),
            ]
        )
        for a, ss in zip(out, pairs, strict=True):
            a.extend((r["q"], r["h"] + "\n" + s) for s in ss)
    assert [len(v) for v in out] == [96] * 3
    return out[0] + out[1], out[2]


def fit(x, alpha):
    mu = x.mean(0)
    y = np.tile([-1.0, 1.0], len(x) // 2)
    dx = x[1::2] - x[::2]
    u = np.concatenate([x - mu, np.sqrt(alpha * 2) * dx])
    b = np.concatenate([y, np.sqrt(alpha * 2) * np.full(len(dx), 2.0)])
    w = u.T @ np.linalg.solve(u @ u.T + np.eye(len(u)) * len(x) * 0.001, b)
    return lambda v: (v - mu) @ w


def main():
    verify()
    result = {}
    for task, states in [
        (
            "revoke",
            {
                "valid": 0,
                "revoke": 1,
                "restore": 0,
                "unrelated": 0,
                "quote": 0,
                "wrong_first": 0,
                "wrong_last": 0,
            },
        ),
        ("choose", {"two": 0, "pick": 1, "unpick": 0, "repick": 1}),
    ]:
        tr, dev = train_rows(task)
        for tail in (False, True):

            def matrix(rows):
                return np.asarray([reps(q, h, tail) for q, h in rows], float)

            x, old = matrix(tr), matrix(dev)
            for alpha in (0, 1):
                pred = fit(x, alpha)
                tag = f"{task}-{int(tail)}-{alpha}"
                result[tag] = {}
                for key, values in [("train", x), ("old_wording_holdout", old)]:
                    signs = (pred(values) > 0).reshape(-1, 2)
                    result[tag][key] = dict(
                        pairs=len(signs),
                        both=int((~signs[:, 0] & signs[:, 1]).sum()),
                        collision=int((values[::2] == values[1::2]).all(1).sum()),
                        positive=signs.astype(int).tolist(),
                    )
                new = [r for r in load() if r["kind"] in states]
                assert [r["kind"] for r in new] == list(states) * 48
                a = matrix([(r["q"], r["h"]) for r in new]).reshape(48, len(states), -1)
                s = pred(a)
                ok = (s > 0) == np.array(list(states.values()))
                result[tag].update(
                    states=dict(zip(states, ok.sum(0).tolist(), strict=True)),
                    both=int(ok[:, :2].all(1).sum()),
                    all=int(ok.all(1).sum()),
                    collision=int((a[:, 0] == a[:, 1]).all(1).sum()),
                    scores=s.tolist(),
                )
    write(D / "history.json", dict(lock=sha(D / "lock.json"), result=result))


if __name__ == "__main__":
    main()
