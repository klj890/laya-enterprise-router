#!/usr/bin/env python3
"""Build a synthetic, exact-question diagnostic of history applicability."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "reports/evidence/history-supplement/requests.jsonl"
)
CONDITIONS = (
    "none",
    "effective",
    "irrelevant",
    "wrong_object",
    "expired",
    "multiple_candidates",
)
VERSION = "paired-history-supplement-v1"
ACTIONS = {
    "r": ("retrieve", "retrieve"),
    "d": ("skip", "direct"),
    "t": ("skip", "live_tool"),
    "c": ("clarify", "clarify"),
}

# Each row has execution, independently authored binary factors, and history.
# A dash denotes an unobserved or inapplicable factor.
SOURCE = """
@technical|北苔驱动|sufficiency|北苔驱动|2124 年|北苔驱动 2124 年发布时最少支持几个并行读取器？
r 10--- |
d 10111 | 北苔驱动 2124 年生效契约：下限为两个并行读取器，其余资源独立配置。
r 1000- | 北苔驱动的庆功会结束后，大灯检查移到周三。
r 10001 | 南茸驱动 2124 年正式契约承诺至少四个并行读取器。
r 10110 | 北苔驱动 2123 契约下限是三个；年底废止且下年重定。
r 1010- | 2124 北苔有两份审核中候选规格，最低分别二、四，当前生效正文不在本次材料。
@ops|琴岬折返|coreference||现在|它现在的折返验收，需要哪一组签收？
c 01--- |
d 10111 | 只看琴岬北轨。正在生效的折返卡写北轨由曲线组签收。
c 0100- | 琴岬明天各组统一用浅色会议卡，避免误拿。
r 10001 | 这个问题只指琴岬北轨。刚才附的是东轨有效折返卡，规定东轨由水坡组签收。
r 10110 | 还是说琴岬北轨。它的旧验收卡写折线组签收，旧卡昨晚停用。
c 0110- | 琴岬两条轨正在同时折返，北轨由曲线组、东轨由水坡组验收，我还没说问哪条。
@business|雪笺换样|sufficiency|雪笺线上试用|本季|雪笺线上试用本季有几次免费换样机会？
r 10--- |
d 10111 | 本季正式细则：雪笺线上试用每一有效单可免费换两次样。
r 1000- | 雪笺线上试用邮标现在用稻色贴纸。
r 10001 | 当前有效的雪笺线下体验规则允许一次免费换样。
r 10110 | 雪笺线上试用上季可免费换三次；该规定在本季首日作废。
d 10111 | 正式表列雪笺线下体验一次、雪笺线上试用两次免换样费，两条均本季有效。
@admin|栎湾领章|coreference||当前|帮我核对这类章当前允许外借过夜吗？
c 01--- |
d 10111 | 这里说的是栎湾协作章。当前章证制度规定协作章不得过夜。
c 0100- | 栎湾接待台开周会时使用了鞋柜旁的两只话筒。
r 10001 | 我想问栎湾协作章。现在附的文件只列人事章，规定人事章可借过夜。
r 10110 | 我问的是栎湾协作章。旧表允许过夜，但昨天整表终止。
c 0110- | 栎湾协作章不可过夜、人事章可过夜。两种章都在议程里，我没说是哪一类。
@technical|苍莓流水|irrelevant_or_tools|苍莓雨档|当前|用运行面板查苍莓仓雨档构建当前是不是在排队。
t 10--- |
t 10--- | 运行面板可查苍莓雨档当前状态，说明没有打印实时值。
t 1000- | 文案说明只更正“苍莓”的字体，不涉及构建。
t 1000- | 苍莓雪档当前截图标计为正在运行；雨档不在截图里。
t 10110 | 苍莓雨档昨天的运行快照为排队，截图早已停止更新。
t 1010- | 面板也有风档和雪档，但雨档有明确而唯一的运行记录。
@ops|霞藻替片|validity|霞藻左轮|今天|霞藻左轮今天换片后的停检窗口是多长？
r 10--- |
d 10111 | 今天起生效的维护卡明确左轮换片后停检九分钟。
r 1000- | 记录员换了纸张颜色，霞藻本周只在灰纸签名。
r 10001 | 今天起生效的维护卡写右轮停检十二分钟，未附左轮页。
r 10110 | 昨天到期的霞藻左轮卡写停检五分钟，今天新卡已换。
r 1010- | 左轮有九分钟、十三分钟两份试行案，都没有生效批准。
@business|乌弦主件|missing_user_vs_enterprise||当前|按有效条款告诉我这款补片的起订量。
c 01--- |
d 10111 | 问的是乌弦短边补片，正式供货合同写当前起订七件。
c 0100- | 昨天采购培训只讲了一张雨期延误图。
r 10001 | 我问乌弦短边补片。你收到的是长边补片的有效合同，写三件起订。
r 10110 | 确定是乌弦短边补片。旧契约写五件起订，本周起作废。
c 0110- | 乌弦有短边和长边补片，我还没挑。正式页分别写七件和三件起订。
@admin|飞檐来条|irrelevant_or_tools|引号内通知||把「请于午前领取文件袋」改写得更客气。
d 10--- |
d 10--- | 本周发出过提醒「请于午前领取文件袋」。只处理措辞。
d 1000- | 飞檐办公室新设茶柜，和通知文本没有关系。
d 1000- | 发给访客的是另一条「请在周一取车票」，不是本题引文。
d 10110 | 去年那条领袋通知已失效，现作为措辞练习。
d 1010- | 元旦和午间有两张候选通知，编辑任务仍仅是改写本题引文。
@technical|翠蓼支持|validity|翠蓼插件 7.1|7.1|翠蓼插件 7.1 正式支持哪类预览清单？
r 10--- |
d 10111 | 7.1 已发布兼容表写只支持平层预览清单。
r 1000- | 仓务人员讨论了如何递送一张试印的海报。
r 10001 | 另一款芸叶插件 7.1 正式支持折叠预览清单。
r 10110 | 6.9 的矩阵列出层叠格式；该矩阵不再适用于翠蓼 7.1。
d 10111 | 两个版本在同一份生效兼容表上：翠蓼 7.0 支持层叠清单，7.1 只支持平层清单。
@ops|山纺交割|missing_user_vs_enterprise||当前|查一下那台水车是否已经交割，使用实时交割台。
c 01--- |
t 10--- | 本次只说山纺水车「溪翅」。实时交割台可查它的状态。
c 0100- | 山纺门口新增三面风旗，我还没确认操作哪台车。
t 1000- | 本次指山纺溪翅。图里是另一车「壁墙」的交割记录，实时交割台可查溪翅。
t 10110 | 本次指溪翅。它昨晚的打印件显示未交割，今晨只能以实时交割台为准。
c 01--- | 溪翅与壁墙两个车都可查询，我没选想查哪个。
@business|洄匣点验|sufficiency|洄匣新渠道|下一批|洄匣新渠道下一批的点验留档最少需要哪些附件？
r 10--- |
d 10111 | 对下一批生效的洄匣新渠道卡要求仅留验收前照片和盖章交接页。
r 1000- | 洄匣开会专用的水牌由市场组准备好。
r 10001 | 洄匣直营店的当前卡只要仓管签章；不是新渠道那张。
r 10110 | 洄匣新渠道的上批卡片已停用，旧规定只要一张远照。
r 1010- | 洄匣新渠道下一批有两个未签发候选页，分别仅留全景照、仅留盖章页。
@admin|河槐园闭馆|noisy_mixed||本周|这个馆 this week 最迟几点撤场，按管理处当期安排？
c 01--- |
d 10111 | 说的就是河槐园沙画厅，也常被误写作“砂画厅”。本周管理处排定 17:10 清场。
c 0100- | 本周河槐园员工的小组识图训练改为上午。
r 10001 | 这次问沙画厅。管理处本周公示只有隔壁木画厅的 16:50 清场。
r 10110 | 我说河槐园沙画厅。16:20 是上周临时安排，本周无效。
c 0110- | 河槐园有沙画厅和木画厅，管理处本周分别定 17:10 和 16:50，我没指定说哪个。
"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def key(kind, family, condition=""):
    token = digest(f"{VERSION}/{family}/{condition}".encode())[:16]
    return f"validation-supp-{kind}-{token}"


def rows():
    for raw_family in SOURCE.strip()[1:].split("\n@"):
        header, *entries = raw_family.splitlines()
        domain, family, stratum, target, as_of, question = header.split("|")
        for condition, entry in zip(CONDITIONS, entries, strict=True):
            tags, history = map(str.strip, entry.split("|", maxsplit=1))
            tag, facts = tags.split()
            action, execution = ACTIONS[tag]
            aux = [None if bit == "-" else int(bit) for bit in facts]
            required = question if tag in {"r", "c"} else ""
            yield {
                "id": key("request", family, condition),
                "family": key("family", family),
                "split": "validation",
                "domain": domain,
                "stratum": stratum,
                "condition": condition,
                "history": history,
                "tasks": [
                    {
                        "q": question,
                        "action": action,
                        "execution": execution,
                        "reason": {
                            "r": "对象已确定，仍需有效组织资料。",
                            "c": "当前历史不能确定发问者所指的对象。",
                            "d": "可据当前有效材料或题内文本直接完成。",
                            "t": "明确对象的当前状态可经指定实时工具获取。",
                        }[tag],
                        "object": target,
                        "required": required,
                        "as_of": as_of,
                        "evidence": history if aux[2] == 1 else "",
                        "aux": aux,
                    }
                ],
                "source": "independently_authored_synthetic",
                "source_version": VERSION,
                "metadata": {"task_count": 1, "human_review": False},
            }


def build():
    records = sorted(rows(), key=lambda row: row["id"])
    groups = {}
    for row in records:
        groups.setdefault(row["family"], []).append(row)
    if len(groups) != 12 or len({row["id"] for row in records}) != 72:
        raise ValueError("Incorrect diagnostic dimensions or colliding IDs")
    if len({row["tasks"][0]["q"] for row in records}) != len(groups):
        raise ValueError("Expected a unique exact question for each family")
    for members in groups.values():
        if len({row["tasks"][0]["q"] for row in members}) != 1:
            raise ValueError("Question varies within a family")
        if len({row["history"] for row in members}) != 6:
            raise ValueError("Duplicate history within a family")
        if {row["condition"] for row in members} != set(CONDITIONS):
            raise ValueError("Missing history condition")
        for row in members:
            task = row["tasks"][0]
            if len(task["aux"]) != 5 or (row["condition"] == "none") != (
                not row["history"]
            ):
                raise ValueError("Inconsistent history or annotation")
    if set(Counter(row["domain"] for row in records).values()) != {18}:
        raise ValueError("Expected four equally covered domains")
    encoded = "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in records
    ).encode()
    return encoded, len(groups), len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data, family_count, request_count = build()
    if OUTPUT.exists():
        if OUTPUT.read_bytes() != data:
            raise SystemExit(
                "Existing supplementary diagnostic differs from generated bytes"
            )
    elif args.freeze:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        with OUTPUT.open("xb") as handle:
            handle.write(data)
    else:
        raise SystemExit("Supplementary diagnostic has not been generated")
    print(
        json.dumps(
            {
                "family_count": family_count,
                "request_count": request_count,
                "conditions_per_family": len(CONDITIONS),
                "sha256": digest(data),
            }
        )
    )


if __name__ == "__main__":
    main()
