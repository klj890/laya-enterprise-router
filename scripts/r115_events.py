"""Text-only history readers. No panel, identifiers, labels or object tables as input."""

import re
import zlib
from difflib import SequenceMatcher
import numpy as np
from r31_coverage import norm
from r53_features import rank, overlap
from r87_features import clean, features

REVOKE = re.compile(
    r"撤[回销除下]|废[止弃]|作废|取消|失效|停止|停用|不再|不执行|不能再|停[发办]|废除|弃用|过期|到期|收回|暂停|无效|取消|不适用|别用|停行|不予执行"
)
RESTORE = re.compile(
    r"恢复|重新|重启|还原|仍然?有效|依然|照旧|维持|未变|依旧|继续[按采执适生有]|重又|重新启用|沿用|重行|还有效|仍按|生效|未曾|不曾|从未|并非|并未|不存在|未被|没有.{0,3}撤|没撤|否认"
)
QUOTE = re.compile(r"“|「|例句|举例|示例|引用|样例|比方|范例|演示|练习")
BOTH = re.compile(
    r"两[者个份种条套项边]|都[在没要是可]|没[有想]?选|未[选定决指]|尚[未无]|还是.*还是|和.+都|与.+都|备选|并列|待[选择定]|和.+哪|或.+还|不确定|暂不|没定|没决定"
)
CANCEL = re.compile(
    r"不算|未定|没[有想]?[好选定]|没决定|还没|犹豫|不选|不定|收回.{0,6}选|撤回.{0,6}选|取消.{0,6}选|暂缓|再想|没拿定"
)
REF = re.compile(
    r"它|[那这][一份个项条边家套种张批本款]|其中|上述|上面|前者|后者|刚才|刚提|该[项目场批店馆]"
)
PICK = re.compile(
    r"只|就|先|选|改[为看查]|定了|换|决定|以.+为准|说的|选定|要的|确定|关注|锁定|谈的|手头|看|那份|处理|集中|想问"
)
ACTUAL = re.compile(
    r"实际|这次|那次|上次|上周|昨天|今日|今天|本批|这批|那批|刚刚|昨[晚天日]|完成|第[一二三四五六七八九0-9]|用了|用了几|实际|收到|实测|实到|查下|这张|那张|刚才"
)
VALUE = re.compile(
    r"\d|为|：|=|应|须|要求|规定|允许|设[定置]|采用|至少|至多|不得|需要|写明|必须|只能|负责|根据|保证|统一|限定"
)


def similarity(a, b):
    x, y = norm(a), norm(b)
    m = SequenceMatcher(None, x, y, autojunk=False).find_longest_match()
    return [overlap(x, y, j) for j in (1, 2, 3)] + [
        min(m.size / 8, 1),
        m.size / max(1, len(x)),
    ]


def evidence(q, h):
    # Classify updates, then rank remaining assertions. Keep original line numbers.
    lines = h.splitlines()
    q = clean(q, "scope")

    def get(i):
        return lines[i - 1] if i else ""

    multi = next(
        (
            i + 1
            for i, s in enumerate(lines)
            if BOTH.search(s) and not QUOTE.search(s) and not REVOKE.search(s)
        ),
        0,
    )
    choice = 0
    undecided = bool(multi)
    changed = 0
    if multi:
        for j in range(multi + 1, len(lines) + 1):
            s = get(j)
            if CANCEL.search(s):
                choice = 0
                undecided = True
                changed = j
            elif PICK.search(s) or not REVOKE.search(s):
                choice = j
                changed = j
                undecided = False
    focus = get(choice) or q
    updates = []
    candidates = []
    ignored = []
    scores = {}
    for j, s in enumerate(lines, 1):
        if multi and j >= multi:
            continue
        if QUOTE.search(s) and (REVOKE.search(s) or RESTORE.search(s)):
            ignored.append(j)
            continue
        if REVOKE.search(s) or RESTORE.search(s):
            updates.append(j)
            continue
        v = similarity(focus, s)
        scores[j] = v[1] + v[2] + v[3] + 0.2 * v[0]
        candidates.append(j)
    best = max(candidates, key=lambda j: scores[j], default=0)
    text = get(best)
    base = similarity(q, text)
    selected = similarity(focus, text)
    active = 0
    event = 0
    related = 0
    rejected = 0
    for j in updates:
        if j <= best:
            continue
        s = get(j)
        affinity = similarity(focus, s)
        common = similarity(text, s)
        strength = max(affinity[3], common[3])
        # Short generic deictic phrases can refer to the previous assertion.
        if (
            strength >= 0.375
            or (strength >= 0.25 and max(affinity[1], common[1]) >= 0.10)
            or re.search(r"^(上[文面述]|刚才|这一条|前面)", s)
        ):
            active = 1 if RESTORE.search(s) else -1
            event = j
            related = strength
        else:
            rejected += 1
    if changed:
        event = changed
    if not multi and (not h or not text):
        target = 0
    elif multi:
        target = choice
    else:
        target = best
    evidence_line = (
        best if best and not undecided and not (choice and selected[3] < 0.375) else 0
    )
    values = [
        *base,
        *selected,
        *similarity(q, get(event)),
        *similarity(text, get(event)),
        bool(best),
        bool(multi),
        undecided,
        bool(choice),
        bool(changed),
        active,
        active == 1,
        active == -1,
        related,
        bool(ignored),
        bool(rejected),
        bool(updates),
        bool(REF.search(q)),
        bool(ACTUAL.search(q)),
        bool(VALUE.search(text)),
        bool(CANCEL.search(get(changed))),
        bool(PICK.search(get(changed))),
        bool(evidence_line),
        len(candidates) > 1,
        len(lines) / 5,
    ]
    return (
        values,
        dict(
            support=evidence_line,
            event=event,
            target=target,
            active=active,
            multi=multi,
            chosen=choice,
        ),
        text,
        get(event),
    )


def tail(h):
    x = np.zeros(128, np.float32)
    s = norm(h.splitlines()[-1]) if h else ""
    for n in (1, 2, 3):
        for i in range(len(s) - n + 1):
            x[zlib.crc32(s[i : i + n].encode()) % 128] += 1
    return x / max(1, np.linalg.norm(x))


def canonical(q, h):
    # Independent semantic arm uses lexical top match and the final other segment.
    ranked = rank(clean(q, "scope"), h)
    if not ranked:
        return "", ""
    _, i, s = ranked[0]
    lines = h.splitlines()
    u = next((lines[j] for j in range(len(lines) - 1, -1, -1) if j != i), "")
    return s, u


def semantic(x, a, b):
    return np.column_stack(
        [
            np.sum(x * a, 1),
            np.sum(x * b, 1),
            np.sum(a * b, 1),
            np.linalg.norm(a, axis=1),
            np.linalg.norm(b, axis=1),
            a.reshape(len(a), 64, 12).sum(2),
            b.reshape(len(b), 64, 12).sum(2),
        ]
    ).astype(np.float32)


def build(pairs, mode):
    if mode == "legacy":
        return np.asarray([features(q, h, "scope") for h, q in pairs], np.float32)
    if mode == "tail":
        return np.stack([tail(h) for h, q in pairs])
    if mode == "event":
        return np.asarray([evidence(q, h)[0] for h, q in pairs], np.float32)
    raise ValueError(mode)
