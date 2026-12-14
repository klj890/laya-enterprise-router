"""Post-hoc score ordering vs actual routing on frozen paired prompts."""

import numpy as np
from r153_inputs import D, groups, fresh, read, write, sha
from r160_score import margin


def paired():
    assert sha(D / "scores.npz") == read(D / "infer.json")["sha"]
    ix = groups(list(fresh()))
    p = np.asarray(ix["RS"][::2])
    s = np.asarray(ix["RS"][1::2])
    n = np.array(ix["C"] + s.tolist())
    out = {}
    with np.load(D / "scores.npz") as z:
        for k in z.files:
            if k == "policy":
                continue
            v = z[k]
            m = margin(v)
            order = m[p] > m[s]
            pos = m[p] >= 0
            neg = m[s] >= 0
            cross = pos & ~neg
            assert not np.any(cross & ~order)
            out[k] = dict(
                ordered=int(order.sum()),
                ties=int((m[p] == m[s]).sum()),
                both_below=int((order & ~pos).sum()),
                both_above=int((order & neg).sum()),
                cross=int(cross.sum()),
                skip_as_clarify=int((cross & (v[s].argmax(1) == 2)).sum()),
                max_hit={
                    str(b): int((m[p] > np.sort(m[n])[::-1][b]).sum())
                    for b in (30, 48, 53)
                },
            )
    return out


if __name__ == "__main__":
    result = paired()
    write(D / "pairs.json", result)
    print({k: result[k] for k in ("R152", "both-max", "pos-max", "run3")})
