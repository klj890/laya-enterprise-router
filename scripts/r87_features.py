"""Scope the explicit header, retain business references and one local evidence tuple."""

from functools import lru_cache
import re
import numpy as np
from r77_binding import signals as original, NEG, STALE, PRED, VALUE, rank

HEADER = re.compile(
    r"^\s*(?:会话|对话|消息|请求)(?:标记|编号|流水号|ID)\s*(?:【[^】]{1,32}】|\[[^\]]{1,32}\])\s*",
    re.I,
)
IDENT = re.compile(r"[A-Za-z]{1,8}[-_]?\d{1,8}")
RULE = re.compile(
    r"制度|规程|标准|细则|规定|办法|规范|政策|条款|上限|限额|应当|要求|允许|默认"
)
INSTANCE = re.compile(
    r"处理|状态|进度|查下|查一下|到了|到哪|有没|完了|情况|还剩|工单|记录|单号|怎么样|最新数据"
)
REF = re.compile(r"它|这[个条份项笔单张]|那[个条份项笔单张]|刚才|前者|后者")
MULTI = re.compile(r"和|或|以及|两|没选|未选|、|还有")


def clean(q, mode):
    if mode in ("legacy", "raw"):
        return q
    q = HEADER.sub("", q)
    return IDENT.sub("", q) if mode == "erase" else q


def local(q, h):
    ids = set(IDENT.findall(q))
    lines = rank(q, h)
    # Compare IDs as sets. Commit to one complete line instead of pooling each column.
    best = max(
        lines,
        key=lambda x: (bool(ids.intersection(IDENT.findall(x[2]))), x[0]),
        default=(0, 0, ""),
    )
    score, _, s = best
    docs = set(IDENT.findall(s))
    match = bool(ids & docs)
    mismatch = bool(ids and docs and not match)
    bad = bool(NEG.search(s) or STALE.search(s))
    form = bool(PRED.search(s) or VALUE.search(IDENT.sub("", s)))
    ref = bool(REF.search(q))
    return [
        bool(ids),
        bool(docs),
        match,
        mismatch,
        bad,
        form,
        score,
        bool(match and form and not bad),
        bool(RULE.search(q)),
        bool(INSTANCE.search(q)),
        ref,
        bool(ref and not h),
        bool(ref and h and MULTI.search(h)),
        min(len(set(IDENT.findall(h))), 2) / 2,
    ]


def features(q, h, mode):
    q = clean(q, mode)
    if mode == "erase":
        h = IDENT.sub("", h)
    x = original(q, h, "inter-bind")
    if mode == "legacy":
        return x
    return x + local(q, h)


@lru_cache(maxsize=90000)
def cached(q, h, mode):
    return features(q, h, mode)


def measures(rows, mode):
    return np.asarray([cached(r["q"], r["h"], mode) for r in rows], np.float32)
