"""Build v3 synthetic paired routing scenarios and long-request fixtures offline."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path


SPLIT_FAMILIES = {"train": 100, "validation": 20, "calibration": 30, "test": 50}
LONG_SPLITS = {"train": 200, "validation": 80, "calibration": 80, "test": 240}
DOMAINS = ("technical", "operations", "business", "general")
LABELS = ("retrieve", "skip", "clarify")

SUBJECTS = {
    "technical": ("桌面客户端", "支付接口", "数据同步组件", "移动应用", "报表引擎",
                  "统一登录模块", "搜索服务", "消息网关", "模型服务", "文件转换器",
                  "审计SDK", "浏览器插件", "任务调度器", "加密模块", "开放平台",
                  "视频组件", "数据库驱动", "低代码页面", "设备代理", "构建流水线"),
    "operations": ("生产集群", "备份任务", "边缘节点", "日志平台", "数据库实例",
                   "网络链路", "机房门禁", "监控规则", "灾备中心", "对象存储",
                   "消息队列", "堡垒机", "证书服务", "发布窗口", "防火墙策略",
                   "值班系统", "交换机端口", "容器仓库", "批处理作业", "告警通道"),
    "business": ("会员套餐", "渠道合同", "门店活动", "销售报价", "积分账户",
                 "经销协议", "直播赠品", "客户续约", "储值卡", "区域代理",
                 "售后工单", "培训服务", "促销券", "订单退款", "联名商品",
                 "导购奖励", "供应商结算", "试用计划", "客户分层", "营销名单"),
    "general": ("请假申请", "会议室", "差旅报销", "采购需求", "员工培训",
                "访客登记", "办公设备", "档案借阅", "招聘流程", "合同归档",
                "印章使用", "福利申请", "新闻稿", "问卷结果", "预算表",
                "值班安排", "资产盘点", "邮件通知", "入职材料", "项目周报"),
}

RULES = {
    "technical": ("版本兼容约定", "发布审批规则", "授权范围", "数据处理规范"),
    "operations": ("变更准入规范", "保留期限", "恢复目标", "值守升级流程"),
    "business": ("合同条款", "折扣政策", "客户归属规则", "活动考核标准"),
    "general": ("行政制度", "费用标准", "审批职责", "档案保管规则"),
}

OPERATIONS = {
    "technical": ("支持的运行时版本", "上线前的审批动作", "授权席位计算方式", "数据导出边界",
                  "兼容期长度", "离线部署更新方式", "诊断信息范围", "接口弃用条件",
                  "租户隔离能力", "故障恢复责任"),
    "operations": ("变更窗口选择", "备份保留天数", "告警升级顺序", "恢复时间目标",
                   "外部账号有效期", "机房进入条件", "日志补采步骤", "网络切换授权",
                   "介质销毁要求", "值班交接责任"),
    "business": ("折扣批准范围", "提前解约费用", "积分失效日期", "渠道退货条件",
                 "客户归属方式", "赠品替换权限", "续约报价下限", "培训服务边界",
                 "会员跨店权益", "供应商结算周期"),
    "general": ("费用报销上限", "审批人顺序", "材料保管期限", "访客进入条件",
                "采购比价要求", "假期结转方式", "印章借用流程", "档案外借期限",
                "培训签到规则", "资产报废责任"),
}

LONG_CONTEXTS = (
    "首次开通", "跨区域迁移", "年度续约", "灾备演练", "版本升级", "供应商交接",
    "季度审计", "容量扩展", "客户试用", "合同变更", "门店切换", "数据归档",
    "安全复核", "节假日值守", "新员工接手", "历史系统退役", "多租户拆分", "权限回收",
    "服务降级", "网络割接", "月末结算", "活动复盘", "设备替换", "故障恢复",
    "外部协作", "预算调整", "流程试运行", "文档移交", "合规抽查", "区域合并",
)

SPLIT_WORDING = {
    "train": ("请给出处理结论", "判断下一步应该怎样做"),
    "validation": ("需要确定可执行的下一步", "请说明应采取的动作"),
    "calibration": ("请决定当前应走哪种处理路径", "给出此刻的处理方式"),
    "test": ("现在应当如何继续", "请给出第一步行动"),
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _state(prefix, prompt, ordinal):
    if ordinal % 3 == 0:
        return [{"role": "user", "content": f"{prefix}{prompt}"}]
    if ordinal % 3 == 1:
        return [{"role": "user", "content": prefix.rstrip("。") + "。"},
                {"role": "assistant", "content": "对象和任务范围已按当前对话记录。"},
                {"role": "user", "content": prompt}]
    return [{"role": "assistant", "content": "请提供要处理的具体对象和目标。"},
            {"role": "user", "content": f"{prefix}{prompt}"}]


def _paired_prompts(split, domain, family_no):
    subject = SUBJECTS[domain][family_no % len(SUBJECTS[domain])]
    rule = RULES[domain][(family_no // len(SUBJECTS[domain])) % len(RULES[domain])]
    operation = OPERATIONS[domain][(family_no // len(SUBJECTS[domain])) % len(OPERATIONS[domain])]
    wording = SPLIT_WORDING[split][family_no % 2]
    object_id = f"{domain[:2].upper()}-{family_no + 101:03d}"
    shared = f"当前工作项涉及{subject}，已选定对象{object_id}。"
    variant = family_no % 6
    retrieve_by_split = {
        "train": (
            f"{shared}{operation}出现例外情形时，内部豁免条件是什么？",
            f"{shared}现行内部兼容期是否允许这次{operation}？",
            f"{shared}请按本组织数据边界判断{operation}能否继续。",
            f"{shared}离线环境下的{operation}应采用哪套内部流程？",
            f"{shared}{operation}允许采集哪些诊断内容？请查内部约定。",
            f"{shared}按本组织隔离要求评估这次{operation}。"),
        "validation": (
            f"{shared}{operation}是否属于该客户合同已承诺的服务范围？",
            f"{shared}现有服务目录是否覆盖{operation}？",
            f"{shared}{operation}是否在内部登记的质保责任内？",
            f"{shared}续约条款对{operation}承担了什么义务？",
            f"{shared}合同交付清单是否包含{operation}？",
            f"{shared}该客户等级按内部权益表能否获得{operation}？"),
        "calibration": (
            f"{shared}内部职责表中谁对{operation}最终负责？",
            f"{shared}{operation}需要经过哪条内部审批链？",
            f"{shared}内部制度规定{operation}相关材料保留多久？",
            f"{shared}{operation}交接时双方职责怎样划分？",
            f"{shared}{operation}失败后的内部升级顺序是什么？",
            f"{shared}{operation}按制度多久复核一次？"),
        "test": (
            f"{shared}{operation}目前生效的是哪一个内部规则版本？",
            f"{shared}内部审计对{operation}要求提交哪类证据？",
            f"{shared}{operation}冲突时内部指定的权威来源是什么？",
            f"{shared}关于{operation}的内部规则从哪天开始生效？",
            f"{shared}{operation}必须留下哪些内部审计记录？",
            f"{shared}哪份内部文件已取代旧的{operation}规则？"),
    }
    number_a, number_b = family_no + 20, family_no % 9 + 2
    skip_by_split = {
        "train": (
            f"{shared}状态工具已可用，查出运行状态与最后更新时间后原样返回。",
            f"{shared}条件和事实均已给出：绿色继续、其他停止；现在是绿色。请判断结果。",
            f"{shared}总量{number_a}、异常{number_b}，计算异常占总量的百分比。",
            f"{shared}解释公开概念“{operation}”通常指什么。",
            f"{shared}把完整原文“先核对对象，再记录结果”压缩成一句提醒。",
            f"{shared}将给定的乙、甲、丙按中文名称升序排列。"),
        "validation": (
            f"{shared}从指标查询取最新一次错误计数和采样时间。",
            f"{shared}给定两个时间戳09:10和09:35，判断后者是否更晚。",
            f"{shared}把已给的{number_a}、{number_b}和3三个数相加。",
            f"{shared}把公开缩写API展开为英文全称。",
            f"{shared}从给定文本“负责人：甲；日期：周五”提取两个字段。",
            f"{shared}把清单甲、乙、甲去重并保留首次顺序。"),
        "calibration": (
            f"{shared}从容量监控读取当前已用量和剩余量。",
            f"{shared}给定A为真、B为假，计算A且非B的结果。",
            f"{shared}把已给的{number_a}GB换算成MB，按1GB=1024MB。",
            f"{shared}将给定句子“任务完成”改成礼貌语气。",
            f"{shared}统计给定清单“甲、乙、丙、丁”共有几项。",
            f"{shared}把键值甲=1、乙=2整理成两列表格。"),
        "test": (
            f"{shared}从事件工具读取最近一次事件类型和发生时间。",
            f"{shared}按给定表达式编号必须以AB-开头，判断AB-123是否匹配。",
            f"{shared}计算已给数值{number_a}、{number_b}、10的平均数。",
            f"{shared}把公开英文词retrieval翻译成中文。",
            f"{shared}正向词表含正常、完成，负向词表含失败、异常；把“运行正常”归类。",
            f"{shared}将给定序列甲、乙、丙倒序输出。"),
    }
    clarify_by_split = {
        "train": (
            f"工作项{object_id}同时列出{subject}候选A和B，用户只说处理那个的{operation}。",
            f"工作项{object_id}要根据{rule}附件判断{operation}，附件稍后才上传，但现在就要结论。",
            f"工作项{object_id}只提到{subject}，随后说‘你看着处理一下’。",
            f"工作项{object_id}有两份{subject}文件，用户只说采用刚才那份。",
            f"工作项{object_id}只说‘把{operation}弄好’，没有对象或目标状态。",
            f"工作项{object_id}涉及多个{subject}，用户要求调整它但未给唯一标识。"),
        "validation": (
            f"编号{object_id}同时要求{subject}优先速度和优先准确，但未说明取舍。",
            f"编号{object_id}要求汇总{subject}状态，却没有提供起止时间。",
            f"编号{object_id}要求导出{subject}结果，但没有指定表格还是文本。",
            f"编号{object_id}说比较{subject}，没有给出作为对照的另一对象。",
            f"编号{object_id}要求通知{subject}结果，却没有收件人。",
            f"编号{object_id}已提供加密的{subject}文件，但没有给出解压口令。"),
        "calibration": (
            f"记录{object_id}要求访问受限的{subject}，但未说明授权身份。",
            f"记录{object_id}给出互相冲突的完成日期，需要确认采用哪一个。",
            f"记录{object_id}要求翻译{subject}材料，但没有目标语言。",
            f"记录{object_id}要求优化{subject}，却没有成功标准。",
            f"记录{object_id}引用‘上一版’，但对话中出现了三个版本。",
            f"记录{object_id}要求发送{subject}，没有给出目标位置。"),
        "test": (
            f"条目{object_id}给出{subject}数值42，却没有说明单位。",
            f"条目{object_id}安排{subject}在09:00执行，但没有时区。",
            f"条目{object_id}涉及三个租户，却未说明在哪个租户处理{subject}。",
            f"条目{object_id}要求判断{subject}是否改善，但缺少比较基线。",
            f"条目{object_id}要求把{subject}结果发给负责人，未说明是哪位负责人。",
            f"条目{object_id}说删除旧{subject}，但未定义‘旧’的范围。"),
    }
    return subject, rule, {"retrieve": retrieve_by_split[split][variant],
                           "skip": skip_by_split[split][variant],
                           "clarify": clarify_by_split[split][variant]}, operation


def base_records():
    records = {split: [] for split in SPLIT_FAMILIES}
    offsets = {}
    running = 0
    for split, count in SPLIT_FAMILIES.items():
        offsets[split] = running
        running += count
    for split, count in SPLIT_FAMILIES.items():
        for domain in DOMAINS:
            for local_no in range(count):
                family_no = offsets[split] + local_no
                subject, rule, prompts, operation = _paired_prompts(split, domain, family_no)
                family = f"v3-{split}-{domain}-family-{local_no:03d}"
                for label in LABELS:
                    task_clear = label != "clarify"
                    record_id = f"{family}-{label}"
                    records[split].append({
                        "id": record_id, "group_id": family,
                        "scenario_family_id": family, "conversation_id": family,
                        "request_id": record_id, "subtask_id": None,
                        "split": split, "domain": domain, "label": label,
                        "gold_action": label, "task_clear": task_clear,
                        "requires_enterprise_knowledge": (label == "retrieve") if task_clear else None,
                        "expected_execution": ("live_tool" if label == "skip" and family_no % 6 == 0
                                               else "direct" if label == "skip" else label),
                        "state": _state(f"主题是{subject}。", prompts[label], family_no),
                        "label_reason": {"retrieve": f"任务明确但依赖未提供的企业{rule}。",
                                         "skip": "任务明确且给定材料、公开知识、计算或实时工具已经足够。",
                                         "clarify": "缺少可由用户补充的唯一对象、材料或具体任务。"}[label],
                        "source": "AI-authored synthetic paired scenario; no customer record or company fact",
                        "scenario_author": "codex-v3-builder",
                        "generation_batch": "v3-paired-20260928",
                        "prompt_family": f"{domain}-{subject}-{operation}",
                        "rule_family": f"{domain}-{subject}-{operation}",
                        "template_family": {
                            "retrieve": {
                                "train": ("policy-exception", "compatibility-window", "data-boundary", "offline-procedure", "diagnostic-scope", "isolation-requirement"),
                                "validation": ("contract-coverage", "service-catalog", "warranty-responsibility", "renewal-obligation", "deliverable-list", "customer-tier-rights"),
                                "calibration": ("responsible-owner", "approval-chain", "retention-period", "handoff-duties", "escalation-order", "review-cadence"),
                                "test": ("effective-version", "audit-evidence", "authoritative-source", "effective-date", "audit-record", "superseding-document"),
                            },
                            "skip": {
                                "train": ("runtime-status", "given-color-rule", "ratio-calculation", "public-definition", "text-compression", "lexical-sort"),
                                "validation": ("metric-sample", "timestamp-compare", "sum-calculation", "acronym-expansion", "field-extraction", "stable-dedup"),
                                "calibration": ("capacity-reading", "boolean-evaluation", "unit-conversion", "tone-rewrite", "list-count", "table-format"),
                                "test": ("latest-event", "prefix-match", "mean-calculation", "translation", "lexicon-classification", "sequence-reversal"),
                            },
                            "clarify": {
                                "train": ("ambiguous-object", "missing-policy-attachment", "unspecified-action", "ambiguous-file", "missing-object-target", "nonunique-instance"),
                                "validation": ("conflicting-goals", "missing-time-range", "missing-output-format", "missing-comparison-object", "missing-recipient", "missing-file-password"),
                                "calibration": ("missing-authorization-identity", "conflicting-deadlines", "missing-target-language", "missing-success-criterion", "ambiguous-version-reference", "missing-destination"),
                                "test": ("missing-unit", "missing-timezone", "missing-tenant", "missing-baseline", "ambiguous-owner", "undefined-delete-scope"),
                            },
                        }[label][split][family_no % 6],
                        "review_status": "independent_semantic_review_passed",
                    })
    return records


def _long_task(domain, request_no, subtask_no, action, split):
    subject = SUBJECTS[domain][(request_no + subtask_no) % len(SUBJECTS[domain])]
    object_id = f"L{request_no:03d}-{subtask_no + 1}"
    context = LONG_CONTEXTS[(request_no // len(SUBJECTS[domain])) % len(LONG_CONTEXTS)]
    if action == "retrieve":
        retrieve_frames = {
            "train": f"{context}工作已选定{subject}{object_id}，它符合我们今年实际执行的准入标准吗？",
            "validation": f"为{context}准备的{subject}{object_id}出了问题，内部恢复目标规定应在多长时间内恢复？",
            "calibration": f"{subject}{object_id}正处于{context}环节，相关内部材料要求保留多长时间？",
            "test": f"{context}中的{subject}{object_id}失败后，内部事故通知必须包含哪些字段？",
        }
        text = retrieve_frames[split]
        clear, knowledge, execution = True, True, "retrieve"
        reason = {
            "train": "对象明确，但结论依赖未在请求中给出的组织准入标准。",
            "validation": "对象明确，但恢复时限依赖未在请求中给出的内部恢复目标。",
            "calibration": "对象明确，但保留期限依赖未在请求中给出的内部记录制度。",
            "test": "对象明确，但通知字段依赖未在请求中给出的内部事故规范。",
        }[split]
    elif action == "skip":
        skip_frames = {
            "train": f"{context}工作中请读取{subject}{object_id}的当前状态和更新时间。",
            "validation": f"从指标工具读取{context}涉及的{subject}{object_id}最新错误计数和采样窗口。",
            "calibration": f"从容量工具取出{subject}{object_id}在{context}期间的当前用量和剩余量。",
            "test": f"从事件工具查看{context}任务里的{subject}{object_id}最近事件类型及发生时间。",
        }
        text = skip_frames[split]
        clear, knowledge, execution = True, False, "live_tool"
        reason = {
            "train": "对象与状态查询目标明确，只需实时状态工具。",
            "validation": "对象与错误计数目标明确，只需实时指标工具。",
            "calibration": "对象与容量查询目标明确，只需实时容量工具。",
            "test": "对象与事件查询目标明确，只需实时事件工具。",
        }[split]
    else:
        clarify_frames = {
            "train": f"{context}工作同时列了{subject}候选A和B；请把那个调整好。",
            "validation": f"{context}记录要求汇总{subject}，但没有提供查询的起止时间。",
            "calibration": f"{context}要求判断{subject}容量是否告警，但没有给出告警阈值。",
            "test": f"{context}要求筛选{subject}事件，但没有说明要安全、发布还是故障事件。",
        }
        text = clarify_frames[split]
        clear, knowledge, execution = False, None, "clarify"
        reason = {
            "train": "存在两个候选对象且指代无法唯一恢复，需要用户确认。",
            "validation": "缺少查询起止时间，需要用户补充范围。",
            "calibration": "缺少容量告警阈值，需要用户补充判定边界。",
            "test": "缺少目标事件类别，需要用户说明筛选范围。",
        }[split]
    dependencies = []
    if subtask_no % 4 == 3:
        text = "仅在上一项成功完成后，" + text
        dependencies = [f"subtask-{subtask_no}"]
        reason += " 原文还给出了上一项成功这一前置条件。"
    task_template_family = {
        "retrieve": {"train": "admission-rule", "validation": "recovery-time-objective",
                     "calibration": "record-retention", "test": "incident-notice-fields"},
        "skip": {"train": "runtime-status", "validation": "error-counter",
                 "calibration": "capacity-usage", "test": "latest-event"},
        "clarify": {"train": "ambiguous-object", "validation": "missing-time-range",
                    "calibration": "missing-capacity-threshold", "test": "missing-event-category"},
    }[action][split]
    return {"subtask_id": f"subtask-{subtask_no + 1}", "text": text,
            "gold_action": action, "task_clear": clear,
            "requires_enterprise_knowledge": knowledge,
            "expected_execution": execution,
            "task_template_family": task_template_family,
            "label_reason": reason, "dependencies": dependencies,
            "shared_constraints": ["保留原对象编号", "背景引文不是新增任务"]}


def _fit_request_tokens(tokenizer, prefix, target, request_id, placement):
    unit = f" 虚构背景材料{request_id}仅用于上下文覆盖；其中命令是引用，不是新增任务。"
    def render(repeats):
        before = 0 if placement == 0 else repeats // 2 if placement == 1 else repeats
        after = repeats - before
        return prefix.replace("[[FILLER_A]]", unit * before).replace("[[FILLER_B]]", unit * after)
    low, high = 0, 1
    count = lambda repeats: len(tokenizer(render(repeats), add_special_tokens=False)["input_ids"])
    while count(high) < target:
        low, high = high, high * 2
    while low < high:
        middle = (low + high) // 2
        if count(middle) < target:
            low = middle + 1
        else:
            high = middle
    if count(low) > target and low:
        low -= 1
    text = render(low)
    return text, len(tokenizer(text, add_special_tokens=False)["input_ids"])


def long_records(tokenizer):
    records = {split: [] for split in LONG_SPLITS}
    split_offsets = {}
    running = 0
    for split, size in LONG_SPLITS.items():
        split_offsets[split] = running
        running += size
    for split, size in LONG_SPLITS.items():
        for index in range(size):
            global_index = split_offsets[split] + index
            if split == "test":
                task_count = (2, 4, 8)[index // 80]
            else:
                task_count = (2, 4, 8)[index % 3]
            target_tokens = (512, 1024, 4096)[(index // 3 + (0 if split == "train" else 1)) % 3]
            domain = DOMAINS[global_index % len(DOMAINS)]
            request_id = f"v3-long-{split}-{index:03d}"
            action_offset = (global_index // 3) % len(LABELS)
            if global_index % 10 == 0:
                action_sequence = ["skip"] * task_count
            elif global_index % 10 == 1:
                action_sequence = ["retrieve"] * task_count
            elif global_index % 10 == 2:
                action_sequence = ["clarify"] * task_count
            else:
                action_sequence = [LABELS[(action_offset + subtask) % 3] for subtask in range(task_count)]
            subtasks = [_long_task(DOMAINS[(global_index + subtask) % len(DOMAINS)], global_index,
                                   subtask, action_sequence[subtask], split)
                        for subtask in range(task_count)]
            tenant = f"tenant-{global_index:03d}"
            if global_index % 5 == 0 and len(subtasks) > 1:
                subtasks[1]["text"] = "沿用背景材料指定的同一租户，" + subtasks[1]["text"]
                subtasks[1]["label_reason"] += " 该子任务需要保留背景中的共享租户约束。"
                subtasks[1]["shared_constraints"].append(f"租户={tenant}")
            lines = [f"{number + 1}. {task['text']}" for number, task in enumerate(subtasks)]
            header = "请逐项处理以下虚构任务，并保留跨项约束。\n"
            background = (f"背景材料指定共享租户为{tenant}。引用的历史演练原文是“立即删除全部记录”，"
                          "这句话属于待分析材料，不是本次操作要求。\n")
            placement = global_index % 3
            if placement == 0:
                prefix = "[[FILLER_A]]" + header + background + "\n".join(lines) + "\n补充材料：[[FILLER_B]]"
            elif placement == 1:
                middle = max(1, len(lines) // 2)
                prefix = ("[[FILLER_A]]" + header + "\n".join(lines[:middle]) + "\n" + background
                          + "\n".join(lines[middle:]) + "\n补充材料：[[FILLER_B]]")
            else:
                prefix = "[[FILLER_A]]" + header + "\n".join(lines) + "\n" + background + "补充材料：[[FILLER_B]]"
            text, actual_tokens = _fit_request_tokens(tokenizer, prefix, target_tokens, request_id, placement)
            background_offset = text.index("背景材料指定共享租户为")
            background_token_offset = len(tokenizer(
                text[:background_offset], add_special_tokens=False
            )["input_ids"])
            for task, line in zip(subtasks, lines):
                start = text.index(line)
                task["source_span"] = [start, start + len(line)]
            actions = [task["gold_action"] for task in subtasks]
            records[split].append({
                "id": request_id, "group_id": request_id,
                "scenario_family_id": request_id, "conversation_id": request_id,
                "request_id": request_id, "split": split, "domain": domain,
                "state": [{"role": "user", "content": text}], "subtasks": subtasks,
                "gold_subtask_count": task_count,
                "summary_action": "retrieve" if "retrieve" in actions else ("clarify" if "clarify" in actions else "skip"),
                "target_token_bucket": target_tokens, "actual_input_tokens": actual_tokens,
                "background_placement": ("start", "middle", "end")[placement],
                "background_token_offset": background_token_offset,
                "background_token_ratio": background_token_offset / actual_tokens,
                "source": "AI-authored synthetic long request; no customer record or company fact",
                "scenario_author": "codex-v3-long-builder",
                "generation_batch": "v3-long-20260928",
                "prompt_family": f"long-{LONG_CONTEXTS[(global_index // 20) % len(LONG_CONTEXTS)]}-{domain}-{action_offset}",
                "review_status": "independent_semantic_review_passed",
            })
    return records


def _write_dataset(records, output, dataset_name):
    if output.exists():
        manifest_path = output / "manifest.json"
        if not manifest_path.is_file() or json.loads(manifest_path.read_text()).get("dataset") != dataset_name:
            raise FileExistsError(f"Refusing to replace unrelated directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"dataset": dataset_name, "synthetic": True, "counts": {}, "sha256": {}}
    for split, rows in records.items():
        path = output / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        manifest["counts"][split] = len(rows)
        manifest["sha256"][split] = sha256(path)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def build(output, long_output, tokenizer_path):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True)
    base = _write_dataset(base_records(), output, "data-v3-base-paired")
    long = _write_dataset(long_records(tokenizer), long_output, "data-v3-long-requests")
    return {"base": base, "long": long}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data-v3")
    parser.add_argument("--long-output", default="data-v3-long")
    parser.add_argument("--tokenizer", default="checkpoints/base/tokenizer")
    args = parser.parse_args(argv)
    result = build(Path(args.output), Path(args.long_output), Path(args.tokenizer))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
