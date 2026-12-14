"""Text-only retrieval and low-cost features. No knowledge of author or panel."""

import re
from difflib import SequenceMatcher
import numpy as np
from r31_coverage import norm

CUES = [
    r"它|他[们的]|那|这|上述|上面|该[项组款]|此[项组款]|前者|后者|刚才|刚说|刚提|同上|其[中余]",
    r"实时|现在|当前|当下|此刻|在线|live|目前|刚刚|最新|正在|进度",
    r"系统|看板|面板|控制台|仪表|后台|平台|监控|查下|调用|查询|拉取|刷新|打开|dashboard",
    r"翻译|译成|转成|转换|改成|改为|改写|排[列序]|缩|总结|概括|提取|整理|转为|英文|摘要|大写|小写|替换|去掉|删|拼成|润色|合并",
    r"多少|几|如何|哪|什么|啥|上限|下限|标准|限额|要求|默认|policy|limit",
]
BACKGROUND = [
    r"[0-9]|[一二三四五六七八九十百千]+[个月天元次人份小时]",
    r"[:：=]|为|按|限|需|应|允许|不超过|最多|采用|定在|不得",
    r"或|两|二选|分别|未定|未选|待定|多个|若干|各有|分为|可选",
    r"指的|说的是|选定|已选|仅指|就是|本次|此次|只看|我指|确定|指定",
    r"旧|废|失效|撤|过期|原来|以前|上月|去年|昨天|曾经|曾用|昨日|前日|历史|作废|不再",
    r"无|未|待|缺|更新|登记|审批|签批|暂|索引|略|空",
]
DATES = r"20\d\d|今年|去年|本月|上月|下月|本周|上周|本季|上季|本年|明年"


def overlap(a, b, n):
    grams = {a[i : i + n] for i in range(len(a) - n + 1)}
    return sum(g in b for g in grams) / max(1, len(grams))


def rank(q, h):
    a = norm(q)
    rows = []
    for i, s in enumerate(h.splitlines()):
        b = norm(s)
        parts = [overlap(a, b, n) for n in (1, 2, 3)]
        rows.append((parts[0] + 2 * parts[1] + parts[2], i, s))
    return sorted(rows, key=lambda x: (-x[0], x[1]))


def select(q, h):
    rows = rank(q, h)
    return rows[0][2] if rows and rows[0][0] > 0 else ""


def features(q, h):
    ranked = rank(q, h)
    top, _, s = ranked[0] if ranked else (0, 0, "")
    if top == 0:
        s = ""
    a, b = norm(q), norm(s)
    second = ranked[1][0] if len(ranked) > 1 else 0
    u = SequenceMatcher(None, a, b, autojunk=False)
    blocks = [z.size for z in u.get_matching_blocks() if z.size]
    ac, bc = (set(re.findall(DATES, v)) for v in (a, b))
    # Count gaps inside an alignment, including a single changed scope character.
    matched = [z for z in u.get_matching_blocks() if z.size]
    gaps = sum(
        v.a > j.a + j.size and v.b > j.b + j.size for j, v in zip(matched, matched[1:])
    )
    return [
        bool(h),
        bool(b),
        min(len(ranked), 8) / 8,
        top,
        top - second,
        *[overlap(x, y, n) for x, y in ((a, b), (b, a)) for n in (1, 2, 3, 4)],
        u.ratio(),
        max(blocks, default=0) / max(1, len(a)),
        min(len(blocks), 5) / 5,
        bool(gaps),
        bool(ac and bc and not ac & bc),
        bool(ac & bc),
        *[bool(re.search(p, q.lower())) for p in CUES],
        *[bool(re.search(p, s.lower())) for p in BACKGROUND],
    ]


def lexical(rows):
    return np.asarray([features(r["q"], r["h"]) for r in rows], dtype=np.float32)


def design(kind, q, signals):
    if kind == "Q":
        return q
    joined = np.tile(signals, (1, 16))
    return joined if kind == "L" else np.column_stack((q, joined))
