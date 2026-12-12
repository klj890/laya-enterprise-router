"""Generate additional train-only phrasing families for RAG action development."""
from __future__ import annotations

import hashlib
import json


TEMPLATES = {
    "direct": (
        "本条消息附上原句「{topic}已完成，请检查输出」。请将原句改成语气平和的一句公告。",
        "输入是 {total} 批{topic}记录，其中 {part} 批需要重跑。仅据这两个数字给出重跑百分比。",
        "输出一个 JSON 对象。字段 item 为「{topic}」，字段 units 为 {total}。所有值都已给出。",
        "已提供完整审查标准「数量大于 {part} 才需要升级」。当前{topic}数量等于 {part}。据此给出结论。",
        "逐字转成英文，只处理随条附上的句子「{topic}将在下午关闭」。",
        "把三个随消息提供的{topic}标签「C{total}、A{part}、B{total}」按首字母排列。",
    ),
    "live_tool": (
        "通过当前运行指标页面读一下{topic}的最近一次吞吐值，只要实时观测，不需要分析。",
        "查询此刻工作台的{topic}待处理列表，返回第一条任务的编号。",
        "读取只读的设备状态面板，告诉我{topic}现在是否在线。",
        "在监测界面查看{topic}当前的使用量及空闲量。",
        "打开现有运行记录查询工具，获取{topic}最近一条已完成记录的时间。",
        "在看板上读取{topic}当前正在执行的批次数，直接汇报数值。",
    ),
    "retrieve": (
        "消息里没有附{topic}的内部审核守则。请查找组织的正式文件，确认触发复审的标准。",
        "请从内部知识库查{topic}的现行归档规范，并列出必须留存的资料。这里未给任何规范正文。",
        "我们正在做{topic}交付，组织验收流程没有随条附上。请查出最终签收角色。",
        "检索{topic}风险评级的内部口径，比较哪两档需要预先批准。没有提供任何档位定义。",
        "当前缺少{topic}数据处理的公司合同条款。请在知识库中查明外部访问的约束。",
        "查阅组织的最新{topic}操作手册，确认允许的恢复步骤。输入只提供了操作对象。",
    ),
    "clarify": (
        "需要处理两份{topic}草案中的一份，只有文件甲与文件乙两个同样合理的选项，目标版本尚未给出。",
        "请用{topic}统计报表做对比。但未指定参与对比的第二个周期，也未给默认选择。",
        "{topic}有两套独立运行环境，请只调整一个。要求没有提供环境标识，两个环境都能匹配描述。",
        "围绕{topic}生成要发给相关人的消息，收件人和可采用的称谓均没有提供。",
        "要把{topic}摘要翻译成对方的语言。上下文未提供对方身份、地区或目标语言。",
        "给{topic}的模板写入负责人。现有输入只说从候选中选，未提供名单或选择条件。",
    ),
}

TOPICS = ("图片质检", "发票整理", "编译产物", "消息连接", "表单迁移", "构件核验", "缓存缓存项", "版本归档")


def development_rows():
    for execution, families in TEMPLATES.items():
        label = "skip" if execution in ("direct", "live_tool") else execution
        for family, template in enumerate(families, 1):
            family_id = f"coverage-{execution}-{family}"
            for variant, topic in enumerate(TOPICS):
                identity = f"{family_id}-{variant}"
                prompt = template.format(topic=topic, part=7 + variant, total=80 + 5 * variant)
                if variant % 2 == 0:
                    prompt = f"背景材料指定共享租户为银砂组{variant}。\n{prompt}"
                yield {"id": identity, "group_id": family_id, "scenario_family_id": family_id,
                       "request_id": identity, "conversation_id": identity, "split": "train",
                       "domain": "synthetic_coverage", "label": label, "expected_execution": execution,
                       "state": [{"role": "user", "content": prompt}]}


def content_sha256(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
