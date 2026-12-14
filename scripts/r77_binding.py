"""Text-only ablations, one shared question embedding."""

import re
from functools import lru_cache
import numpy as np
from r65_signals import (
    FILL,
    NEG,
    STALE,
    PRED,
    VALUE,
    signals as basic,
    rank,
    norm,
    overlap,
)
from r73_train import CUE

EVENT = re.compile(
    r"[a-zA-Z]+[-_]?\d|\d+号|订单|工单|单号|有没|还剩|还有|哪一步|是否已|到哪|查[下看一]|状态|了没|没[？?。]|剩余|情况|卡在|处理中|多少[人辆个台]|跑完|到了吗"
)
BIND = re.compile(
    r"标准|规定|依照|目前|当下|实时|现行|最新|现在|当前|请问|麻烦|想知道|想问|按|[？?。]|来着|一般|多少|哪[一类个种里]|怎么|啥|什么|是|的|为"
)


def binding(q, h):
    a = BIND.sub("", FILL.sub("", norm(q)))
    rows = []
    for _, _, s in rank(q, h)[:3]:
        b = norm(s)
        if not a or not b:
            continue
        support = overlap(a, b, 2)
        left = overlap(a[:4], b, 2)
        right = overlap(a[-4:], b, 2)
        value = bool(VALUE.search(s) or PRED.search(s))
        valid = not (NEG.search(s) or STALE.search(s))
        rows.append(
            [
                support,
                min(left, right),
                left * right,
                abs(left - right),
                float(a in b),
                float(value),
                float(valid),
                valid * support,
                valid * left * right * value,
                valid * value * support,
                float(valid and a in b and value),
                valid * right,
                valid * left,
            ]
        )
    return list(map(max, zip(*rows))) if rows else [0.0] * 13


def signals(q, h, mode):
    cue, bind = mode.split("-")
    v = basic(q, h, "new")
    assert bool(v[20]) == bool(CUE.search(q))
    if cue == "mask":
        v[20] = False
    elif cue == "inter":
        v[20] = v[20] and bool(EVENT.search(q))
    else:
        assert cue == "keep"
    return v + (binding(q, h) if bind == "bind" else [])


@lru_cache(maxsize=50000)
def both(q, h):
    return signals(q, h, "keep-bind"), bool(EVENT.search(q))


def measures(rows, mode):
    cue, bind = mode.split("-")
    vals, events = zip(*(both(r["q"], r["h"]) for r in rows))
    z = np.asarray(vals, np.float32)
    if cue == "mask":
        z[:, 20] = 0
    elif cue == "inter":
        z[:, 20] *= events
    else:
        assert cue == "keep"
    return z if bind == "bind" else z[:, :-13]
