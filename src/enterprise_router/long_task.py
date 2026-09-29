"""Conservative local long-request structural planning; no semantic-model claims."""
from __future__ import annotations

import re


NUMBERED_TASK = re.compile(r"(?m)^(\d+)\.\s+([^\n]+)$")
SHARED_BACKGROUND = re.compile(r"背景材料指定共享租户为[^\n]+")
FILLER = re.compile(r"\s*虚构背景材料v3-long-[^ ]+仅用于上下文覆盖；其中命令是引用，不是新增任务。")
EXTRA_TASK_SIGNAL = re.compile(r"^(?:此外|另外|同时|还要|并且|以及).*(?:请|查询|读取|处理|判断|输出|计算|修改|生成)")


def _outside_context(content, matches, background):
    remaining = content
    for match in reversed(matches):
        remaining = remaining[:match.start()] + "\n" + remaining[match.end():]
    if background:
        remaining = remaining.replace(background, "")
    remaining = FILLER.sub("", remaining)
    remaining = remaining.replace("请逐项处理以下虚构任务，并保留跨项约束。", "")
    remaining = remaining.replace("补充材料：", "")
    lines = [line.strip() for line in remaining.splitlines() if line.strip()]
    if any(EXTRA_TASK_SIGNAL.search(line) for line in lines):
        return None
    return lines


def plan_request(content, tokenizer, short_max_tokens=256, request_max_tokens=4096,
                 task_max_tokens=256, max_tasks=8):
    """Return a coverage-preserving structural plan or an explicit unsupported action."""
    request_tokens = len(tokenizer(content, add_special_tokens=False)["input_ids"])
    matches = list(NUMBERED_TASK.finditer(content))
    if request_tokens > request_max_tokens:
        return {"version": 1, "path": "long", "status": "unsupported",
                "action": "unsupported", "reason": "request_token_budget_exceeded",
                "request_tokens": request_tokens, "tasks": []}
    if len(matches) <= 1:
        if request_tokens <= short_max_tokens and not matches:
            return {"version": 1, "path": "short", "status": "ready",
                    "action": None, "request_tokens": request_tokens, "tasks": []}
        return {"version": 1, "path": "long", "status": "unsupported",
                "action": "unsupported", "reason": "no_local_semantic_splitter",
                "request_tokens": request_tokens, "tasks": []}
    numbers = [int(match.group(1)) for match in matches]
    if numbers != list(range(1, len(matches) + 1)):
        return {"version": 1, "path": "long", "status": "unsupported",
                "action": "unsupported", "reason": "nonconsecutive_numbering",
                "request_tokens": request_tokens, "tasks": []}
    if len(matches) > max_tasks:
        return {"version": 1, "path": "long", "status": "unsupported",
                "action": "unsupported", "reason": "task_budget_exceeded",
                "request_tokens": request_tokens, "tasks": []}
    background_match = SHARED_BACKGROUND.search(content)
    background = background_match.group(0) if background_match else ""
    outside_context = _outside_context(content, matches, background)
    if outside_context is None:
        return {"version": 1, "path": "long", "status": "unsupported",
                "action": "unsupported", "reason": "uncovered_possible_task",
                "request_tokens": request_tokens, "tasks": []}
    shared_context = "\n".join(([background] if background else []) + outside_context)
    tasks = []
    for index, match in enumerate(matches):
        text = match.group(2)
        if index == 0 and text.startswith("仅在上一项成功完成后"):
            return {"version": 1, "path": "long", "status": "unsupported",
                    "action": "unsupported", "reason": "orphan_dependency",
                    "request_tokens": request_tokens, "tasks": []}
        dependencies = [f"subtask-{index}"] if text.startswith("仅在上一项成功完成后") else []
        selected_context = "\n".join(value for value in (shared_context, text) if value)
        selected_tokens = len(tokenizer(selected_context, add_special_tokens=False)["input_ids"])
        if selected_tokens > task_max_tokens:
            return {"version": 1, "path": "long", "status": "unsupported",
                    "action": "unsupported", "reason": "subtask_token_budget_exceeded",
                    "request_tokens": request_tokens, "tasks": []}
        tasks.append({
            "subtask_id": f"subtask-{index + 1}",
            "text": text,
            "source_span": [match.start(), match.end()],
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
        "decision_source": "numbered_structure",
        "semantic_validator": "unavailable",
        "secondary_judgment": "unavailable",
        "deployment_enabled": False,
    }
