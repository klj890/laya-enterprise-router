"""Check source spans and dependencies across equivalent synthetic layouts."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

from enterprise_router.long_task import plan_request


CONTEXT = "仅限演练环境，已附状态文本，工具只读。"
TASKS = (
    "读取面板当前连接数。",
    "仅在上一项成功完成后，按内部复核手册核对连接数。",
    "把已附状态『Ready』译成中文。",
    "在第1项和第3项成功完成后，汇总已给状态。",
    "计算所给两个计数 7 和 12 的和。",
    "核对未附的内部归档规范。",
    "从状态面板读取当前待处理数。",
    "仅在上一项成功完成后，按内部复核规则给出判断。",
)
DEPENDENCIES = ([], ["subtask-1"], [], ["subtask-1", "subtask-3"], [], [], [], ["subtask-7"])
LAYOUTS = {
    "decimal": ("", "{i}. ", None),
    "chinese": ("", "{i}、", None),
    "parentheses": ("", "（{i}）", None),
    "headed_bullets": ("任务清单：\n", "- ", None),
    "markdown_heading": ("## 任务清单\n", "* ", None),
    "unscoped_bullets": ("", "- ", "ambiguous_bullet_list"),
}


def render(count, header, marker):
    text = CONTEXT + "\n" + header
    expected = []
    for index, task in enumerate(TASKS[:count], 1):
        line = marker.format(i=index) + task
        expected.append({"subtask_id": f"subtask-{index}", "text": task,
                         "source_span": [len(text), len(text) + len(line)],
                         "dependencies": DEPENDENCIES[index - 1], "shared_context": CONTEXT})
        text += line + "\n"
    return text, expected


def scenarios():
    for count in (2, 4, 8):
        for layout, (header, marker, reason) in LAYOUTS.items():
            content, tasks = render(count, header, marker)
            yield f"{layout}-{count}", content, [] if reason else tasks, reason

    quote = "```text\n任务清单：\n- 查过期规则\n- 读取样例状态\n```"
    yield "single_quote", f"用一句话概括引用材料。\n{quote}", [], None
    markdown_quote = "> 任务清单：\n> - 查过期规则\n> - 读取样例状态"
    yield "markdown_quote", f"只翻译以下引用。\n{markdown_quote}", [], None
    content, tasks = render(2, "任务清单：\n", "- ")
    for task in tasks:
        task["source_span"] = [offset + len(quote) + 1 for offset in task["source_span"]]
        task["shared_context"] = f"{quote}\n{CONTEXT}"
    yield "quote_and_real_bullets", f"{quote}\n{content}", tasks, None
    yield "interrupted_section", "任务清单：\n- 读取状态\n中间还有未指定语义的段落\n- 核对规范", [], "ambiguous_bullet_list"
    yield "nested_section", "任务清单：\n- 读取状态\n  - 查询其他对象\n- 核对规范", [], "ambiguous_bullet_list"
    yield "mixed_layout", "任务清单：\n1. 读取状态\n- 核对规范", [], "ambiguous_bullet_list"
    yield "mixed_marker", "任务清单：\n- 读取状态\n+ 核对规范", [], "ambiguous_bullet_list"


def inspect(tokenizer):
    cases = list(scenarios())
    findings = []
    for name, content, gold, expected_reason in cases:
        result = plan_request(content, tokenizer)
        if expected_reason:
            success = result["path"] == "long" and result.get("reason") == expected_reason and not result["tasks"]
        elif gold:
            success = result["status"] == "ready_structural_only" and len(result["tasks"]) == len(gold) and all(
                all(actual[key] == expected for key, expected in reference.items())
                for actual, reference in zip(result["tasks"], gold, strict=True)
            )
        else:
            success = result["path"] == "short" and result["status"] == "ready" and not result["tasks"]
        findings.append({"id": name, "expectation": "unsupported" if expected_reason else "long" if gold else "short",
                         "passed": success, "expected_tasks": len(gold), "observed_tasks": len(result["tasks"]),
                         "path": result["path"], "status": result["status"], "reason": result.get("reason")})
    status = Counter((case["expectation"], case["passed"]) for case in findings)
    return {"scope": "authored synthetic layout development cases; structure only",
            "cases_sha256": hashlib.sha256(json.dumps(cases, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
            "parser_sha256": hashlib.sha256(Path("src/enterprise_router/long_task.py").read_bytes()).hexdigest(),
            "summary": {kind: {"pass": status[kind, True], "total": status[kind, True] + status[kind, False]}
                        for kind in ("long", "short", "unsupported")}, "cases": findings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained("checkpoints/run-3/tokenizer", local_files_only=True)
    result = inspect(tokenizer)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
