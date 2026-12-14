"""No annotations or layout identifiers are accepted by the normal reader."""

from difflib import SequenceMatcher
import re
import numpy as np
from r31_coverage import norm
from r115_events import REVOKE, RESTORE, QUOTE

NEG = re.compile("并未|没有.{0,3}撤|不曾|不存在|并非|未被|没有.{0,3}废|谣言|未曾|没撤")
STOP = re.compile(
    r"请帮我确认|请帮我确人|我想知道|帮我查吓|请问|帮我|规定|要求|标准|规则|原来|原先|通知|条文|条款|原文|执行|细则|当前|现在|原有|原定|生效|恢复|撤销|撤回|作废|废止|继续|重新|多少|哪个|什么|如何|哪种|怎么|应该|policy|的|按|为|是|对|与|在|和|从|将|已|原|用|请|有|吗|呢|里|了|应|要|把|说|给|到|去|[^\w]+",
    re.I,
)


def form(s):
    return "|".join(norm(p) for p in STOP.split(s) if norm(p))


def polarity(s):
    if QUOTE.search(s) and re.search("引用|示例|例句|举例|教学|练习|范例|只供", s):
        return 0
    if (
        NEG.search(s)
        or RESTORE.search(s)
        or re.search(
            "重启|重用|复效|复行|再度|重行|沿用|启用|重新采用|照旧|再按|复用|重施|还原|仍按|仍有效",
            s,
        )
    ):
        return 1
    if REVOKE.search(s) or re.search(
        "废掉|不再|退役|撤掉|撤下|终止|停掉|中止|取消|废去|废弃|停办|不予执行|不适用|废了|撤了|停了|不算数|撤去",
        s,
    ):
        return -1
    return 0


def chunks(q, s):
    # Match only contiguous spans shared by question and a putative evidence line.
    blocks = []
    for piece in q.split("|"):
        if len(piece) < 2:
            continue
        for a, _, n in SequenceMatcher(
            None, piece, s, autojunk=False
        ).get_matching_blocks():
            if n >= 2:
                blocks.append(piece[a : a + n])
    return sorted(dict.fromkeys(blocks), key=len, reverse=True)


def coverage(k, s):
    if not k:
        return 0.0
    if k in s:
        return 1.0
    return SequenceMatcher(None, k, s, autojunk=False).find_longest_match().size / len(
        k
    )


def read_scope(q, h):
    lines = h.splitlines()
    signs = [polarity(s) for s in lines]
    if not any(signs):
        return None
    focus = form(q)
    pool = [
        (i + 1, form(s))
        for i, s in enumerate(lines)
        if not signs[i] and not QUOTE.search(s)
    ]
    evidence = [(chunks(focus, s), i) for i, s in pool]
    terms, index = max(evidence, key=lambda r: sum(map(len, r[0])), default=([], 0))
    if not terms:
        terms = sorted(
            [v for v in focus.split("|") if len(v) > 1], key=len, reverse=True
        )
    keys = terms[:2]
    if len(keys) == 1 and len(keys[0]) >= 5:
        mid = (len(keys[0]) + 1) // 2
        keys = [keys[0][:mid], keys[0][mid:]]
    obj, field = (keys + ["", ""])[:2]
    updates = [
        (j + 1, sign, coverage(obj, form(lines[j])), coverage(field, form(lines[j])))
        for j, sign in enumerate(signs)
        if sign and j + 1 > index
    ]
    return index, obj, field, updates


def features(parsed, mode, events, oracle=None):
    if not parsed:
        return [0.0] * 16, 0
    index, obj, field, updates = parsed
    if mode == "full":
        return list(events[20:36]), 0
    matches = []
    latest = 0
    active = 0
    for n, sign, x, y in updates:
        if oracle is not None:
            x = oracle[n][0] if oracle[n][0] is not None else x
            y = oracle[n][1] if oracle[n][1] is not None else y
        if mode == "split":
            y = y if x == 1 else 0.0
            accept = x == 1 and y >= 0.66
        else:
            accept = x * y >= 0.94
        if accept:
            latest, active = n, sign
        matches.append((x, y, sign, x * y, min(x, y), float(accept)))
    last = matches[-1] if matches else (0,) * 6
    return [
        *last,
        float(index > 0),
        float(latest > 0),
        active,
        float(active < 0),
        float(active > 0),
        float(bool(matches) and latest != updates[-1][0]),
        sum(t[5] for t in matches) / 4,
        max((t[3] for t in matches), default=0),
        max((t[3] for t in matches if t[2] == 1), default=0),
        max((t[3] for t in matches if t[2] == -1), default=0),
    ], latest


def oracle_lines(row, mode):
    return {
        j + 1: (
            float(row["a"] in s) if mode in ("object", "both") else None,
            float(row["f"] in s) if mode in ("field", "both") else None,
        )
        for j, s in enumerate(row["h"].splitlines())
    }


def compute(pairs, ev, modes, oracle_rows=None):
    out = {k: [] for k in modes}
    mask = []
    log = []
    for i, (h, q) in enumerate(pairs):
        parsed = read_scope(q, h)
        mask.append(bool(parsed))
        trace = [list(parsed[:3]) if parsed else [], []]
        for m in modes:
            oracle = (
                oracle_lines(oracle_rows[i], m) if oracle_rows is not None else None
            )
            v, n = features(parsed, "joint" if oracle is not None else m, ev[i], oracle)
            out[m].append(v)
            trace[1].append(n)
        log.append(trace)
    return (
        {m: np.asarray(v, np.float32) for m, v in out.items()},
        np.array(mask, np.float32),
        log,
    )
