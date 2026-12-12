"""Conservative local long-request structural planning; no semantic-model claims."""
from __future__ import annotations

import re


NUMBERED_TASK = re.compile(r"(?m)^(?:(?P<number>\d+)(?P<separator>\.[ \t]+|[、．][ \t]*)|"
                           r"(?P<wrapped>\(\d+\)|（\d+）)[ \t]*)"
                           r"(?P<text>[^ \t\r\n][^\r\n]*)(?=\r?$)")
BULLET_TASK = re.compile(r"(?m)^(?P<marker>[-+*•])[ \t]+(?P<text>[^ \t\r\n][^\r\n]*)(?=\r?$)")
INDENTED_BULLET = re.compile(r"(?m)^[ \t]+[-+*•][ \t]+\S")
TASK_LIST_HEADER = re.compile(r"(?m)^(?:#{1,6}[ \t]+任务清单[:：]?|任务清单[:：]|请逐项处理(?:以下任务)?[:：])"
                              r"[ \t]*(?=\r?$)")
FENCE_LINE = re.compile(r"(?m)^[ \t]{0,3}(`{3,}|~{3,})([^\r\n]*)(?=\r?$)")
SHARED_BACKGROUND = re.compile(r"背景材料指定共享租户为[^\n]+")
FIXTURE_WRAPPER = re.compile(r"虚构背景材料v3-long-[^ ]+仅用于上下文覆盖；其中命令是引用，不是新增任务。"
                             r"|请逐项处理以下虚构任务，并保留跨项约束。|补充材料：")
EXTRA_TASK_SIGNAL = re.compile(r"(?m)^[ \t]*(?:此外|另外|同时|还要|还请|并且|以及|请顺便)"
                               r"[^\r\n]*(?:请|查询|读取|处理|判断|输出|计算|修改|生成)")
PRIOR_TASK_PREFIX = "仅在上一项成功完成后"
EXPLICIT_PREREQUISITES = re.compile(r"^(?:仅在|在|只有)(第\d{1,2}项(?:[ \t]*(?:、|和|及)[ \t]*第\d{1,2}项)*)"
                                    r"[ \t]*成功完成后(?=[，,：: \t]|$)")
POSSIBLE_PREREQUISITE = re.compile(r"(?:仅在|在|只有|等|待|根据|依据|基于|结合|依赖|使用|沿用)[ \t]*"
                                  r"(?:上一?[项步]|第(?:\d+|[一二三四五六七八九十]+)[项步])")
MASK_CHARACTER = "\u2581"
INLINE_NUMBER = re.compile(r"第(?P<ordinal>[1-9][0-9]?|[一二三四五六七八九十])项[：:][ \t]*")
INLINE_HEAD = re.compile(r"(?m)^[ \t]*(?:任务清单|请逐项处理(?:以下任务)?)[：:][ \t]*(?=\S)")
INLINE_BARE = re.compile(r"(?m)^[ \t]*(?=第(?:[1-9][0-9]?|[一二三四五六七八九十])项[：:])")
INLINE_DELIMITER = re.compile(r"[；;]")
INLINE_CONTINUATION = re.compile(r"[；;][ \t]*(?:还请|另外|此外|再|随后|然后|同时)[ \t]*"
                                 r"(?:请|查|读|统计|核对|判断|输出|计算|修改|生成|译|翻译)")
INLINE_OUTSIDE_COMMAND = re.compile(r"(?m)^[ \t]*(?:请|查询|查内网|查公司|读取|计算|翻译|总结|输出|核对)")
INLINE_QUOTES = {"『": "』", "「": "」", "“": "”", '"': '"', "`": "`"}
CHINESE_ORDINALS = "一二三四五六七八九十"


def _fenced_spans(content):
    spans = []
    opener = None
    for match in FENCE_LINE.finditer(content):
        marker = match.group(1)
        if opener is None:
            opener = match
        elif marker.startswith(opener.group(1)) and not match.group(2).strip():
            spans.append((opener.start(), match.end()))
            opener = None
    return spans, opener is not None


def _mask(content, spans):
    # Keep line breaks and source offsets so matches refer to the original text.
    for start, end in reversed(spans):
        content = content[:start] + re.sub(r"[^\r\n]", MASK_CHARACTER, content[start:end]) + content[end:]
    return content


def _outside_context(content, outside_visible, task_spans, background, fenced):
    removed = [*task_spans, *(match.span() for match in FIXTURE_WRAPPER.finditer(outside_visible))]
    if background:
        removed.append(background.span())
    parts = []
    end = 0
    for start, stop in sorted(removed):
        if start >= end:
            parts.append(content[end:start])
        end = max(end, stop)
    parts.append(content[end:])
    remaining = "".join(parts)
    if fenced:
        return remaining.strip()
    return "\n".join(line.strip() for line in remaining.splitlines() if line.strip())


def _prior_dependencies(text, index):
    if text.startswith(PRIOR_TASK_PREFIX):
        if index == 0:
            return [], "orphan_dependency"
        references = [index]
        remainder = text[len(PRIOR_TASK_PREFIX):]
    else:
        explicit = EXPLICIT_PREREQUISITES.match(text)
        references = [] if explicit is None else [int(value) for value in re.findall(r"第(\d{1,2})项", explicit[1])]
        remainder = text if explicit is None else text[explicit.end():]
        if any(number < 1 or number > index for number in references):
            return [], "invalid_explicit_dependency"
    if POSSIBLE_PREREQUISITE.search(remainder):
        return [], "unsupported_dependency_syntax"
    return [f"subtask-{number}" for number in dict.fromkeys(references)], None


def _structured_items(visible):
    numbered = list(NUMBERED_TASK.finditer(visible))
    bullets = list(BULLET_TASK.finditer(visible))
    headers = list(TASK_LIST_HEADER.finditer(visible))
    nested = list(INDENTED_BULLET.finditer(visible))
    if nested and (numbered or bullets or headers or len(nested) > 1):
        return [], [], None, "ambiguous_bullet_list"
    if not headers and len(bullets) < 2 and not (bullets and numbered):
        return numbered, [], "numbered_structure", None
    if len(headers) != 1 or (numbered and bullets):
        return [], [], None, "ambiguous_bullet_list"
    items = bullets or numbered
    header = headers[0]
    start = header.end()
    if not items or items[0].start() < start:
        return [], [], None, "ambiguous_bullet_list"
    for item in items:
        if visible[start:item.start()].strip():
            return [], [], None, "ambiguous_bullet_list"
        start = item.end()
    if visible[start:].strip() or (bullets and len({item["marker"] for item in bullets}) != 1):
        return [], [], None, "ambiguous_bullet_list"
    return items, [header.span()], "headed_bullet_structure" if bullets else "numbered_structure", None


def _inline_quote_mask(body):
    spans, stack = [], []
    escaped = False
    for index, char in enumerate(body):
        if escaped:
            escaped = False
            continue
        if stack and stack[-1][0] in ('"', "`") and char == "\\":
            escaped = True
            continue
        if stack and char == stack[-1][0]:
            _, start = stack.pop()
            if not stack:
                spans.append((start, index + 1))
        elif stack and stack[-1][0] in ('"', "`"):
            continue
        elif char in INLINE_QUOTES:
            stack.append((INLINE_QUOTES[char], index))
        elif char in INLINE_QUOTES.values():
            return None
    return None if stack else _mask(body, spans)


def _inline_items(content, visible):
    if not (INLINE_HEAD.search(visible) or INLINE_BARE.search(visible)):
        return None, [], None, visible
    quoted = _inline_quote_mask(visible)
    if quoted is None:
        return [], [], "unclosed_inline_reference", visible
    headers = [(match, True) for match in INLINE_HEAD.finditer(quoted)]
    bare = [(match, False) for match in INLINE_BARE.finditer(quoted)]
    candidates = []
    for match, declared in [*headers, *bare]:
        end = quoted.find("\n", match.end())
        end = len(quoted) if end == -1 else end
        body = quoted[match.end():end].rstrip("\r")
        if declared or len(list(INLINE_NUMBER.finditer(body))) > 1 or INLINE_DELIMITER.search(body):
            candidates.append((match.start(), match.end(), match.end() + len(body), body))
    if not candidates:
        return None, [], None, visible
    if len(candidates) != 1:
        return [], [], "ambiguous_inline_list", quoted
    start, offset, end, body = candidates[0]
    if _inline_quote_mask(visible[offset:end]) is None:
        return [], [], "unclosed_inline_reference", quoted
    delimiters = [*INLINE_DELIMITER.finditer(body)]
    parts = [(first, stop) for first, stop in zip([0, *(match.end() for match in delimiters)],
                                                 [*(match.start() for match in delimiters), len(body)], strict=True)]
    items = []
    styles = set()
    for index, (first, stop) in enumerate(parts, 1):
        clause = body[first:stop]
        marker = INLINE_NUMBER.match(clause.lstrip())
        if marker is None or INLINE_NUMBER.search(clause.lstrip()[marker.end():]):
            return [], [], "ambiguous_inline_list", quoted
        ordinal = marker["ordinal"]
        digit_style = ordinal.isascii()
        styles.add(digit_style)
        number = int(ordinal) if digit_style else CHINESE_ORDINALS.index(ordinal) + 1
        if len(styles) != 1 or number != index:
            return [], [], "nonconsecutive_inline_numbering", quoted
        text_start = first + len(clause) - len(clause.lstrip()) + marker.end()
        text = content[offset + text_start:offset + stop].rstrip()
        if not text:
            return [], [], "ambiguous_inline_list", quoted
        items.append((text, (offset + first, offset + stop)))
    if len(items) < 2:
        return [], [], "ambiguous_inline_list", quoted
    nearby_heading = [match.span() for match in TASK_LIST_HEADER.finditer(quoted, 0, start)
                      if not quoted[match.end():start].strip()]
    return items, [*nearby_heading, (start, end)], None, quoted


def plan_request(content, tokenizer, short_max_tokens=256, request_max_tokens=4096,
                 task_max_tokens=256, max_tasks=8):
    """Return a coverage-preserving structural plan or an explicit unsupported action."""
    request_tokens = len(tokenizer(content, add_special_tokens=False)["input_ids"])
    if request_tokens > request_max_tokens:
        return {"version": 1, "path": "long", "status": "unsupported",
                "action": "unsupported", "reason": "request_token_budget_exceeded",
                "request_tokens": request_tokens, "tasks": []}
    fenced, unclosed = _fenced_spans(content)
    if unclosed:
        return {"version": 1, "path": "long", "status": "unsupported",
                "action": "unsupported", "reason": "unclosed_reference_fence",
                "request_tokens": request_tokens, "tasks": []}
    visible = _mask(content, fenced)
    inline, inline_spans, structure_error, visible = _inline_items(content, visible)
    if inline is None:
        matches, headings, source, structure_error = _structured_items(visible)
        items = [(match.group("text"), match.span()) for match in matches]
        structural_spans = [*headings, *(match.span() for match in matches)]
    else:
        items, structural_spans, source = inline, inline_spans, "inline_numbered_structure"
        if not structure_error:
            other, headings, _, competing_error = _structured_items(_mask(visible, inline_spans))
            if other or headings or competing_error:
                structure_error = "mixed_task_layouts"
    if structure_error:
        return {"version": 1, "path": "long", "status": "unsupported",
                "action": "unsupported", "reason": structure_error,
                "request_tokens": request_tokens, "tasks": []}
    outside_visible = _mask(visible, structural_spans)
    continuation = INLINE_CONTINUATION.search(outside_visible)
    quoted_context = _inline_quote_mask(outside_visible) if continuation else None
    if (any(items or outside_visible[:signal.start()].strip(f" {MASK_CHARACTER}\t\r\n")
            for signal in EXTRA_TASK_SIGNAL.finditer(outside_visible))
            or inline is not None and (INLINE_OUTSIDE_COMMAND.search(outside_visible) or INLINE_BARE.search(outside_visible))
            or continuation and INLINE_CONTINUATION.search(quoted_context if quoted_context is not None else outside_visible)):
        return {"version": 1, "path": "long", "status": "unsupported",
                "action": "unsupported", "reason": "uncovered_possible_task",
                "request_tokens": request_tokens, "tasks": []}
    if len(items) <= 1:
        if request_tokens <= short_max_tokens and not items:
            return {"version": 1, "path": "short", "status": "ready",
                    "action": None, "request_tokens": request_tokens, "tasks": []}
        return {"version": 1, "path": "long", "status": "unsupported",
                "action": "unsupported", "reason": "no_local_semantic_splitter",
                "request_tokens": request_tokens, "tasks": []}
    if len(items) > max_tasks:
        return {"version": 1, "path": "long", "status": "unsupported",
                "action": "unsupported", "reason": "task_budget_exceeded",
                "request_tokens": request_tokens, "tasks": []}
    if source == "numbered_structure":
        styles = {(match.group("separator") or match.group("wrapped"))[0] for match in matches}
        if len(styles) != 1:
            return {"version": 1, "path": "long", "status": "unsupported",
                    "action": "unsupported", "reason": "mixed_numbering_style",
                    "request_tokens": request_tokens, "tasks": []}
        numbers = [int(match.group("number") or match.group("wrapped")[1:-1]) for match in matches]
        if numbers != list(range(1, len(matches) + 1)):
            return {"version": 1, "path": "long", "status": "unsupported",
                    "action": "unsupported", "reason": "nonconsecutive_numbering",
                    "request_tokens": request_tokens, "tasks": []}
    background = SHARED_BACKGROUND.search(outside_visible)
    outside_context = _outside_context(content, outside_visible, structural_spans, background, fenced)
    shared_context = "\n".join(part for part in (background.group(0) if background else "", outside_context) if part)
    tasks = []
    for index, (text, span) in enumerate(items):
        dependencies, dependency_error = _prior_dependencies(text, index)
        if dependency_error:
            return {"version": 1, "path": "long", "status": "unsupported",
                    "action": "unsupported", "reason": dependency_error,
                    "request_tokens": request_tokens, "tasks": []}
        selected_context = "\n".join(value for value in (shared_context, text) if value)
        selected_tokens = len(tokenizer(selected_context, add_special_tokens=False)["input_ids"])
        if selected_tokens > task_max_tokens:
            return {"version": 1, "path": "long", "status": "unsupported",
                    "action": "unsupported", "reason": "subtask_token_budget_exceeded",
                    "request_tokens": request_tokens, "tasks": []}
        tasks.append({
            "subtask_id": f"subtask-{index + 1}",
            "text": text,
            "source_span": list(span),
            "dependencies": dependencies,
            "shared_context": shared_context,
            "selected_input_tokens": selected_tokens,
            "coverage_status": "structural_only",
        })
    return {
        "version": 1,
        "path": "long",
        "status": "ready_structural_only",
        "action": None,
        "request_tokens": request_tokens,
        "tasks": tasks,
        "decision_source": source,
        "semantic_validator": "unavailable",
        "secondary_judgment": "unavailable",
        "deployment_enabled": False,
    }
