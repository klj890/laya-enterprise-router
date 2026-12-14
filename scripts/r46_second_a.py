#!/usr/bin/env python3
"""Blind review of visible A prompts from their Chinese wording only."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path


DATE = r"\d{4}-\d{2}-\d{2}"
QUOTED = r'[“「]([^”」]+)[”」]'
DATED_RECORDS = (
    rf"(?P<entity>.+)有效期自{DATE}至{DATE}（含首尾），(?P<field>.+?)为.+。",
    rf"(?P<entity>.+)此页起讫{DATE}到{DATE}，起讫日均有效。(?P<field>.+?)用.+。",
    rf"{DATE}—{DATE}（含端点）生效通知：(?P<entity>.+?)的(?P<field>.+?)核定为.+，期外查另册。",
    rf"日历落在含首尾的{DATE}—{DATE}时，(?P<entity>.+?)的(?P<field>.+?)为.+。",
    rf"业务日落在{DATE}到{DATE}之间（含两日）的(?P<entity>.+?)使用该条：(?P<field>.+?)(?=\d).+。",
    rf"(?P<field>.+?)定为.+。对象(?P<entity>.+?)，适用日限{DATE}至{DATE}两日及中间日期。",
    rf"(?P<entity>.+)｜(?P<field>.+?)：.+。仅涵盖{DATE}起至{DATE}止，两端计入。",
    rf"(?P<entity>.+)条文摘录。{DATE}和{DATE}及两日之间适用，(?P<field>.+?)设为.+。",
)
CONDITIONAL_RECORDS = (
    r"(?P<entity>.+?)取分类“.+”才按本段：(?P<field>.+?)采用.+。",
    r"(?P<entity>.+?)本页限“.+”。这类的(?P<field>.+?)登记为.+。",
    r"“.+”专用｜(?P<entity>.+?)的(?P<field>.+?)：.+。未列其他条件。",
    r"仅供“.+”类办理：(?P<entity>.+?)的(?P<field>.+?)，数值.+。",
    r"(?P<entity>.+?)条款：当且仅当分类项为“.+”时，(?P<field>.+?)为.+。",
    r"(?P<entity>.+?)以各分类分开制定；本单针对“.+”，(?P<field>.+?)=.+。",
    r"版本附注：《(?P<entity>.+?)》本条只收“.+”类，(?P<field>.+?)记.+。",
    r"(?P<entity>.+?)审批摘录：(?P<field>.+?)(?:每周\s*)?\d.+，适用范围限定在“.+”。",
)
STATIC_RECORDS = (
    r"(?P<entity>.+?)的(?P<field>.+?)是.+，余栏见独立记录。",
    r"(?P<field>.+?)在(?P<entity>.+?)单独设项，填写.+。",
    r"经办注：(?P<entity>.+?)本项核定，(?P<field>.+?)记作.+。其他对象独立核定。",
    r"登记对象为(?P<entity>.+?)。该对象按.+?执行(?P<field>.+?)。",
    r"(?P<entity>.+?)｜(?P<field>.+?)核定为.+。本摘录只列该字段。",
    r"(?P<entity>.+?)字段字典：(?P<field>.+?)\s*=\s*.+。",
    r"属(?P<entity>.+?)的配置摘录：(?P<field>.+?)＝.+；按对象维护。",
    r"(?P<field>.+?)：.+。本页归(?P<entity>.+?)，不得用于别的对象。",
    r"《(?P<entity>.+?)》本段只确认(?P<field>.+?)，记录是.+。",
    r"(?P<entity>.+?)此行的字段名为“(?P<field>.+?)”，值是.+。",
    r"对象台账 / (?P<entity>.+?)｜此条登记的(?P<field>.+?)：.+。",
    r"从(?P<entity>.+?)抄出单栏：(?P<field>.+?)：.+。",
    r"现行记录中，(?P<entity>.+?)的“(?P<field>.+?)”这一档列.+。",
    r"(?P<entity>.+?)专用细则写明，(?P<field>.+?)采用.+。",
    r"仅针对(?P<entity>.+?)：(?P<field>.+?)为.+。",
    r"《(?P<entity>.+?)》的作业单列为：(?P<field>.+?)(?=\d).+，为此对象专项。",
)


def find_scope(patterns, history):
    for pattern in patterns:
        match = re.fullmatch(pattern, history)
        if match:
            return match["entity"], match["field"].strip()
    raise ValueError(f"Unrecognized record wording: {history}")


def review_single(history, question):
    dates = re.findall(DATE, history)
    if dates:
        entity, field = find_scope(DATED_RECORDS, history)
        asked_dates = re.findall(DATE, question)
        if not asked_dates:
            return "C", "omitted date"
        start, end = dates
        applies = start <= asked_dates[0] <= end
        reason = "date applicability"
    elif any(re.fullmatch(pattern, history) for pattern in CONDITIONAL_RECORDS):
        entity, field = find_scope(CONDITIONAL_RECORDS, history)
        category = re.findall(QUOTED, history)[0]
        asked_category = re.findall(QUOTED, question)
        if not asked_category:
            return "C", "omitted category"
        applies = category == asked_category[0]
        reason = "category applicability"
    else:
        entity, field = find_scope(STATIC_RECORDS, history)
        applies = True
        reason = "object and field applicability"
    return ("D" if entity in question and field in question and applies else "R"), reason


def stated_category(question, categories):
    for category in categories:
        name = re.escape(category)
        if re.search(
            rf"按{name}办时|选{name}时|的{name}(?:条|档|[，,]|支路)|"
            rf"走{name}[，,]|[“「]{name}[”」]|给{name}用的|{name}项[，,]|"
            rf"里{name}用|选中{name}这一类|只按{name}办|只涉及{name}生效|这单是{name}[，,]",
            question,
        ):
            return category
    return None


def review_category(history, questions, primary):
    value_category, value_field = primary
    secondary = next(
        match
        for fragment in history
        if (match := re.fullmatch(r"(.+?)档。(.+?)：.+。", fragment))
    )
    available = {value_category: value_field, secondary[1]: secondary[2]}
    current = next(
        (match[1] for line in history if (match := re.match(r"本单选(.+?)。", line))),
        None,
    )
    residual = next(
        (match[1] for line in history if (match := re.fullmatch(r"已归(.+?)，数值页未附。", line))),
        None,
    )
    incoming = next(
        (
            match.groups()
            for line in history
            if (match := re.fullmatch(r"来件已归(.+?)，这一档未填写(.+?)。", line))
        ),
        None,
    )
    unregistered = any("类型尚未登记" in line for line in history)

    reviewed = []
    for question in questions:
        if re.search(r"实时台|实时系统|在线上看板|从线上看板|live dashboard", question):
            reviewed.append(("T", "live system"))
            continue
        if re.search(r"现成文字：|改下文案，|做个文本处理：|这个文字操作：", question):
            reviewed.append(("D", "text transformation"))
            continue

        explicit = stated_category(question, available)
        if explicit:
            reviewed.append(
                ("D" if available[explicit] in question else "R", "explicit category")
            )
            continue

        if "刚交过来的那一类" in question:
            reviewed.append(
                ("R" if incoming else "C", "incoming item reference")
            )
        elif incoming and incoming[1] in question:
            reviewed.append(("R", "incoming item with explicit blank field"))
        elif current:
            reviewed.append(
                ("D" if available[current] in question else "R", "explicit current choice")
            )
        elif residual and unregistered:
            reviewed.append(("U", "filing reported but current category unregistered"))
        elif residual and incoming and residual != incoming[0]:
            reviewed.append(("U", "bare filing and incoming category differ"))
        elif residual:
            reviewed.append(
                ("D" if available[residual] in question else "R", "filing plus applicable excerpt")
            )
        elif incoming and re.search(r"目前这一路|那条线", question):
            reviewed.append(("U", "potential current versus incoming reference"))
        else:
            reviewed.append(("C", "category selection absent"))
    return reviewed


def review_combined(history, questions):
    """Apply manually checked rules to exceptional multi-fragment wording."""
    if any(re.search(r"废止|即时收回|整张刚撤|即刻撤下", line) for line in history):
        return [
            ("R", "withdrawn rule")
            if re.search(r"活动补刻|借椅|外侧玻璃|鉴别头", question)
            else ("D", "unaffected field")
            for question in questions
        ]

    headings = Counter(line.partition("：")[0] for line in history)
    if max(headings.values()) > 1:
        return [
            ("R", "conflicting rules")
            if re.search(r"重算|红戳|单价|清空后", question)
            else ("D", "unaffected field")
            for question in questions
        ]

    if any(re.search(r"练场卡权益表|归档档级表|红轨即|试饮发签额度", line) for line in history):
        return [("D", "compose or read supporting excerpt") for _ in questions]

    if any("擦洗遍数以换班单为准" in line for line in history):
        return [
            ("U", "authority of cleaning requirements as shift order is unclear")
            if "擦托盘" in question
            else ("D", "applicable details agree")
            for question in questions
        ]

    if any(re.search(r"挂牌提示|换新客服问答|双向另见值班稿", line) for line in history):
        return [("D", "applicable detail retained across excerpts") for _ in questions]

    raise ValueError(f"Unrecognized multi-fragment record wording: {history}, {questions}")


def review(history, questions):
    if len(history) == 1 and len(questions) == 1:
        return [review_single(history[0], questions[0])]
    for fragment in history:
        primary = re.fullmatch(r"适用(.+?)档｜(.+?)=.+。", fragment)
        if primary:
            return review_category(history, questions, primary.groups())
    return review_combined(history, questions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="Print decisions and review reasons")
    args = parser.parse_args()
    source = Path("checkpoints/r41-research/A-blind.jsonl")
    output = Path("reports/evidence/r46/A-review.json")
    decisions = {}
    counts = Counter()
    with source.open(encoding="utf-8") as stream:
        for raw_row in stream:
            row_id, history, questions = json.loads(raw_row)
            reviewed = review(history, questions)
            assert len(reviewed) == len(questions), row_id
            assert str(row_id) not in decisions, row_id
            decisions[str(row_id)] = "".join(label for label, _ in reviewed)
            for question, (label, reason) in zip(questions, reviewed, strict=True):
                counts[label, reason] += 1
                if args.audit:
                    print(row_id, label, reason, question, sep=" | ")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(decisions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for (label, reason), count in sorted(counts.items()):
        print(label, count, reason)


if __name__ == "__main__":
    main()
