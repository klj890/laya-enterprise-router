"""R65 text-only feature extraction, frozen before reading the new author panels."""

from functools import lru_cache
import re
from difflib import SequenceMatcher
import numpy as np
from r53_features import rank, features, overlap, DATES
from r31_coverage import norm

NEG = re.compile(
    r"不含|索引|目录|参见|详见|未列|未填|未给|未定|未载|未附|另查|没写|没有给|未写|未提供|待补|暂缺|仅提|只提|不列|只列|只有标题|暂无|空白|留空|无记录"
)
STALE = re.compile(
    r"废止|作废|撤销|撤回|停用|取消|失效|过期|旧[版规值制档条表]|已废|不再|往年|去年|上月|已被替|原先|曾经|仅供追溯|已到期|历史版本"
)
VALUE = re.compile(
    r"\d|[一二两三四五六七八九十百千万]+[个月天元次人份小时秒周页台张件份级]|[a-z]{2,}",
    re.I,
)
PRED = re.compile(
    r"[:：=]|为|按|取|采用|使用|允许|只[能收限]|定为|由|规定|可以|需要|须|不得|不能|限|指定|负责|必须|通过|执行|保留|至少|最多|默认|支持|选择|设成|填写|发送|置于"
)
SCOPE = re.compile(r"仅限|适用|限于|针对|范围|只对|只限|专用|不适用")
TIME = re.compile(DATES)
FILL = re.compile(
    r"麻烦|帮忙|给我|请问|请|帮我|查一下|核一下|问下|核下|说一下|确认下|说下|当前|现在|现行|本公司|的|要多少|是多少|多少|什么|哪个|如何|怎样|是啥|几[个天次人元]|具体数值|数值|上限是多少|能否|limit|policy|发我|标准为|是多少|吗|呢|啊"
)


def describe(q, s):
    a, b = FILL.sub("", norm(q)), norm(s)
    x, y = set(TIME.findall(a)), set(TIME.findall(b))
    stale = bool(STALE.search(s))
    invalid = bool(NEG.search(s))
    value = bool(VALUE.search(s))
    assertion = bool(PRED.search(s))
    blocks = [
        t
        for t in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
        if t.size
    ]
    gap = any(
        k.a > j.a + j.size and k.b > j.b + j.size for j, k in zip(blocks, blocks[1:])
    )
    return [
        invalid,
        stale,
        value,
        assertion,
        bool(x and y and not x & y),
        bool(SCOPE.search(s)),
        bool(a and a in b),
        overlap(a, b, 1),
        overlap(a, b, 2),
        overlap(a, b, 3),
        overlap(a[:4], b, 2),
        overlap(a[-4:], b, 2),
        gap,
        bool(value or assertion) and not (invalid or stale),
    ]


def signals(q, h, mode):
    if mode == "raw":
        return features(q, h)
    ranked = [v for v in rank(q, h) if v[0] > 0]
    if mode == "empty":
        ranked = []
    elif mode != "full":
        ranked = ranked[: 1 if mode == "one" else 2]
    if mode in ("one", "two", "empty"):
        return features(q, "\n".join(r[2] for r in ranked))
    if mode == "full":
        return features(q, h)
    assert mode in ("null", "new", "rich")
    rows = [(s, describe(q, s)) for _, _, s in ranked]
    candidates = [(s, v) for s, v in rows if not any(v[i] for i in (0, 1, 4))]
    if mode == "rich":
        candidates = rows
    z = features(q, "\n".join(s for s, v in candidates))
    if mode == "null":
        return z
    first = candidates[0][1] if candidates else [0] * 14
    extra = [
        bool(candidates),
        len(candidates) / 2,
        any(v[0] for s, v in rows),
        any(v[1] for s, v in rows),
        any(v[4] for s, v in rows),
        any(v[13] for s, v in candidates),
    ]
    return z + first + extra


@lru_cache(maxsize=150000)
def cached(q, h, mode):
    return signals(q, h, mode)


def measures(rows, mode):
    return np.array([cached(r["q"], r["h"], mode) for r in rows], np.float32)
