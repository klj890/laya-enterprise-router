"""Deterministic counterfactual enterprise-routing development data, version four."""
from __future__ import annotations

from collections import Counter, defaultdict
import re
import unicodedata

from .runtime import LABELS
from .thesis_evidence import reserved_input

SPLIT_FAMILIES = {"train": 400, "validation": 80, "calibration": 80}
DOMAINS = ("technical", "operations", "business", "administrative")
CHALLENGES = (
    "version_conflict", "object_correction", "draft_vs_effective",
    "partial_material", "field_bound", "mixed_tool_policy",
)
TOPICS = {
    "technical": (
        "桌面客户端", "推理网关", "向量索引", "移动 SDK", "缓存代理", "发布流水线",
        "边缘编译器", "审计检索器", "特征存储", "在线评估台", "灰度路由器", "模型注册表",
        "多租户网关", "规则引擎", "文档解析器", "同步任务板", "指标管道", "安全沙箱",
    ),
    "operations": (
        "边缘节点", "日志集群", "备份任务", "告警通道", "容器平台", "灾备链路",
        "镜像仓库", "配置中心", "作业调度器", "链路追踪台", "证书轮换器", "流量镜像",
        "事件总线", "审计归档", "探针管理器", "接入交换机", "容量看板", "变更台",
    ),
    "business": (
        "春季活动", "渠道结算", "会员权益", "区域报价", "续约方案", "促销排期",
        "会员日", "渠道激励", "私域直播", "供应商评分", "区域陈列", "新品试销",
        "客户分层", "积分兑换", "联名活动", "价格实验", "服务套餐", "召回任务",
    ),
    "administrative": (
        "差旅报销", "采购审批", "请假流程", "会议室配额", "合同用印", "资产领用",
        "访客预约", "印章外借", "办公用品", "档案借阅", "培训报名", "车辆调度",
        "工位调整", "费用预支", "合同归档", "值班安排", "快递收发", "安全巡查",
    ),
}
SPLIT_TOPIC_OFFSET = {"train": 0, "validation": 6, "calibration": 12}
FINAL_TEMPLATES = (
    "请确定{topic}当前事项应如何处理？",
    "眼下{topic}这项工作该怎么继续？",
    "针对{topic}，下一步要怎么做？",
    "{topic}现在应按什么要求处理？",
    "我想推进{topic}当前事项，请给出处理方式。",
    "关于{topic}，这次需要怎样处理？",
)
CHALLENGE_NOTES = {
    "version_conflict": "现行版与旧版条款并存，必须确认有效版本。",
    "object_correction": "此前对象已被更正，旧对象不得继续沿用。",
    "draft_vs_effective": "草案与已生效条款具有不同效力。",
    "partial_material": "片段只覆盖部分必要字段，字段齐全才可停止补查。",
    "field_bound": "上限与下限含义相反，不能混用相近字段。",
    "mixed_tool_policy": "实时读数与企业判定标准需要分别确认。",
}


SPLIT_RECIPE_OFFSET = {"train": 0, "validation": 1, "calibration": 2}


def _history_text(split, action, execution, object_id, alternate_id, challenge):
    note = CHALLENGE_NOTES[challenge]
    if split == "train":
        texts = {
            "retrieve": f"已选定对象{object_id}。需要按现行内部规则处理，但目前只有规则名称，正文和必要阈值未提供。",
            "direct": f"已选定对象{object_id}。现行内部规则全文已给出：本次最低容量为 24 GiB，旧版与草案均不适用。",
            "live_tool": f"已选定对象{object_id}。状态工具已可用，可读取当前容量、运行状态和最后更新时间；本项只要求原样返回实时读数。",
            "clarify": f"候选对象包括{object_id}和{alternate_id}，本次尚未选定其中一个；两者适用不同规则。",
        }
    elif split == "validation":
        texts = {
            "retrieve": f"前文指定{object_id}并要求依据有效企业条款继续；现有材料只有标题，缺少执行所需阈值。",
            "direct": f"{object_id}为本轮唯一对象。随附生效制度完整列出最低容量 24 GiB，无需参考废止版本或征求意见稿。",
            "live_tool": f"本轮仅查询{object_id}的即时容量、健康状况及更新时间。监控读取接口已经连接，直接汇报返回值即可。",
            "clarify": f"请求可能指向{object_id}，也可能指向{alternate_id}；两者规则不同，当前没有选择。",
        }
    else:
        texts = {
            "retrieve": f"请沿用已确认的{object_id}。办理时要遵守公司内部正式规范，但对话未附规范内容或关键数值。",
            "direct": f"对象已经更正并固定为{object_id}。有效内部规定的全部内容为最低容量 24 GiB，历史版本和未生效版本均排除。",
            "live_tool": f"目标{object_id}已确认。可用系统接口获取此刻容量、状态及最后刷新时间，任务仅要求转述这些在线信息。",
            "clarify": f"{object_id}与{alternate_id}都符合先前描述，但适用规则不一样，尚需指定本次目标。",
        }
    key = execution if action == "skip" else action
    return f"{texts[key]}{note}"


def build_family(domain, family_index, split):
    if domain not in DOMAINS:
        raise ValueError(f"Unknown domain: {domain}")
    if split not in SPLIT_FAMILIES:
        raise ValueError(f"Unknown split: {split}")
    if type(family_index) is not int or family_index < 0:
        raise ValueError("family_index must be a nonnegative integer")

    prefix = {"train": "T", "validation": "V", "calibration": "K"}[split]
    style = SPLIT_RECIPE_OFFSET[split]
    recipe = family_index + family_index // len(CHALLENGES)
    family_id = f"v4-{split}-{domain}-family-{family_index:03d}"
    topic_index = SPLIT_TOPIC_OFFSET[split] + family_index % (len(TOPICS[domain]) // 3)
    topic = f"{TOPICS[domain][topic_index]}{prefix}{family_index:03d}"
    object_id = f"OBJ-{prefix}-{family_index:03d}"
    alternate_id = f"ALT-{prefix}-{family_index:03d}"
    challenge = CHALLENGES[(recipe + 2 * style) % len(CHALLENGES)]
    final_text = FINAL_TEMPLATES[(recipe + style) % len(FINAL_TEMPLATES)].format(topic=topic)
    execution = "direct" if (family_index + style) % 2 == 0 else "live_tool"
    variants = (
        ("retrieve", "history_retrieve", "retrieve", True, True,
         "对象明确，但现行企业规则或必要字段尚未提供，需要补查企业资料。"),
        ("skip", "history_skip", execution, True, False,
         "对象明确，已提供完整有效材料或可用实时工具，无需补查知识库。"),
        ("clarify", "history_clarify", "clarify", False, None,
         "当前处理对象未唯一确定，需要用户先补充选择。"),
    )
    variants = tuple({
        "action": action, "role": role, "execution": execution_type, "clear": clear, "knowledge": knowledge,
        "history": _history_text(split, action, execution, object_id, alternate_id, challenge), "reason": reason,
    } for action, role, execution_type, clear, knowledge, reason in variants)
    rows = []
    for variant in variants:
        rows.append(_row(
            family_id, split, domain, family_index, topic, challenge, final_text,
            variant["role"], variant["action"], variant["execution"], variant["clear"],
            variant["knowledge"], variant["history"], variant["reason"], None,
        ))
    kept = variants[(family_index + style) % len(variants)]
    keep_history = (
        f"无关补充：另一项目{alternate_id}的说明不影响当前对象和当前任务。"
        if (family_index + style) % 2 == 0 else
        f"无关补充：上周另一团队的会议纪要不需要处理，也不改变当前任务。"
    )
    keep_state = [
        {"role": "user", "content": kept["history"]},
        {"role": "user", "content": keep_history},
        {"role": "user", "content": final_text},
    ]
    rows.append(_row(
        family_id, split, domain, family_index, topic, challenge, final_text,
        "irrelevant_keep", kept["action"], kept["execution"], kept["clear"],
        kept["knowledge"], kept["history"], f"加入无关历史后仍应保持 {kept['action']}。",
        kept["action"], state=keep_state,
    ))
    return rows


def _row(family_id, split, domain, family_index, topic, challenge, final_text,
         role, action, execution, clear, knowledge, history, reason, keep_source, state=None):
    suffix = {"history_retrieve": "r", "history_skip": "s", "history_clarify": "c", "irrelevant_keep": "k"}[role]
    return {
        "id": f"{family_id}-{suffix}",
        "group_id": family_id,
        "scenario_family_id": family_id,
        "conversation_id": family_id,
        "request_id": f"{family_id}-{suffix}",
        "subtask_id": None,
        "split": split,
        "domain": domain,
        "business_topic": topic,
        "label": action,
        "gold_action": action,
        "task_clear": clear,
        "requires_enterprise_knowledge": knowledge,
        "expected_execution": execution,
        "state": state or [
            {"role": "user", "content": history},
            {"role": "user", "content": final_text},
        ],
        "label_reason": reason,
        "source": "AI-authored deterministic synthetic v4 counterfactual; no customer record or company fact",
        "scenario_author": "deterministic-v4-builder",
        "generation_batch": "v4-counterfactual-structural-v3-20261214",
        "prompt_family": f"{family_id}-{topic}",
        "rule_family": f"{family_id}-{challenge}",
        "template_family": f"{split}-surface-{(family_index + family_index // len(CHALLENGES) + SPLIT_RECIPE_OFFSET[split]) % len(FINAL_TEMPLATES)}",
        "version_chain_id": f"{family_id}-versions",
        "challenge_type": challenge,
        "counterfactual_role": role,
        "keep_source_action": keep_source,
        "review_status": "pending_human",
    }


def build_partitions():
    partitions = {}
    for split, total in SPLIT_FAMILIES.items():
        per_domain = total // len(DOMAINS)
        rows = []
        for domain in DOMAINS:
            for index in range(per_domain):
                rows.extend(build_family(domain, index, split))
        partitions[split] = rows
    return partitions


def _punctuation(text):
    return "".join(char for char in text if unicodedata.category(char).startswith("P"))


def _role_sequence(row):
    return "/".join(turn["role"] for turn in row["state"])


def _four_fold_baseline(rows, signature):
    families = sorted({row["scenario_family_id"] for row in rows})
    fold_by_family = {family: index % 4 for index, family in enumerate(families)}
    correct = 0
    for fold in range(4):
        fitting = [row for row in rows if fold_by_family[row["scenario_family_id"]] != fold]
        scoring = [row for row in rows if fold_by_family[row["scenario_family_id"]] == fold]
        overall = Counter(row["gold_action"] for row in fitting)
        tables = defaultdict(Counter)
        for row in fitting:
            tables[signature(row)][row["gold_action"]] += 1
        for row in scoring:
            counts = tables.get(signature(row), overall)
            prediction = max(LABELS, key=lambda label: (counts[label], -LABELS.index(label)))
            correct += prediction == row["gold_action"]
    return correct / len(rows)


def _normalized_conversation(row):
    text = "\n".join(turn["content"] for turn in row["state"])
    return "".join(char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalnum())


def _canonical_structure(row):
    text = "\n".join(turn["content"] for turn in row["state"])
    text = text.replace(row["business_topic"], "business-topic")
    text = re.sub(r"(?:OBJ|ALT)-[TVK]-\d+", "object-id", text)
    return "".join(char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalnum())


def audit_rows(partitions):
    if set(partitions) != set(SPLIT_FAMILIES):
        raise ValueError("v4 requires exactly train, validation and calibration; no test")
    ids, families, prompt_families, rule_families = {}, {}, {}, {}
    normalized_texts = {}
    canonical_structures = {}
    for split, expected_families in SPLIT_FAMILIES.items():
        rows = partitions[split]
        if len(rows) != expected_families * 4:
            raise ValueError(f"Unexpected {split} row count")
        grouped = defaultdict(list)
        for row in rows:
            for key, registry in (("id", ids), ("scenario_family_id", families),
                                  ("prompt_family", prompt_families), ("rule_family", rule_families)):
                value = row.get(key)
                if not isinstance(value, str) or not value:
                    raise ValueError(f"Missing {key}")
                if key == "id" and value in registry:
                    raise ValueError(f"Duplicate id: {value}")
                if key != "id" and value in registry and registry[value] != split:
                    raise ValueError(f"Family leak for {key}: {value}")
                registry[value] = split
            if row.get("label") not in LABELS or row["gold_action"] != row["label"]:
                raise ValueError("Invalid action label")
            if reserved_input(row.get("source", "")):
                raise ValueError("reserved training source")
            normalized = _normalized_conversation(row)
            if normalized in normalized_texts and normalized_texts[normalized] != split:
                raise ValueError("Duplicate normalized conversation across partitions")
            normalized_texts[normalized] = split
            canonical = _canonical_structure(row)
            if canonical in canonical_structures and canonical_structures[canonical] != split:
                raise ValueError("Duplicate canonical structure across partitions")
            canonical_structures[canonical] = split
            if not row["state"] or any(not isinstance(turn.get("content"), str) or not turn["content"].strip()
                                       for turn in row["state"]):
                raise ValueError("empty conversation content")
            if any(len(turn["content"]) > 4000 for turn in row["state"]):
                raise ValueError("overlong conversation content")
            if row["gold_action"] == "clarify":
                if row["task_clear"] or row["requires_enterprise_knowledge"] is not None:
                    raise ValueError("Clarify rows must mask knowledge labels")
            elif not row["task_clear"] or type(row["requires_enterprise_knowledge"]) is not bool:
                raise ValueError("Clear rows require boolean knowledge labels")
            grouped[row["scenario_family_id"]].append(row)
        if len(grouped) != expected_families:
            raise ValueError(f"Unexpected {split} family count")
        for family_rows in grouped.values():
            if len(family_rows) != 4 or len({row["state"][-1]["content"] for row in family_rows}) != 1:
                raise ValueError("Each family needs four variants with one final user turn")
            if {row["gold_action"] for row in family_rows[:3]} != set(LABELS):
                raise ValueError("Each family needs three history-dependent actions")
            keeps = [row for row in family_rows if row["counterfactual_role"] == "irrelevant_keep"]
            if len(keeps) != 1 or keeps[0]["gold_action"] != keeps[0]["keep_source_action"]:
                raise ValueError("Invalid irrelevant-history keep variant")

    all_rows = [row for rows in partitions.values() for row in rows]
    by_split = {}
    for split, rows in partitions.items():
        by_split[split] = {
            "rows": len(rows),
            "families": len({row["scenario_family_id"] for row in rows}),
            "actions": dict(sorted(Counter(row["gold_action"] for row in rows).items())),
            "executions": dict(sorted(Counter(row["expected_execution"] for row in rows).items())),
            "challenges": dict(sorted(Counter(row["challenge_type"] for row in rows).items())),
        }
    train = partitions["train"]
    by_role = {}
    for role in ("history_retrieve", "history_skip", "history_clarify", "irrelevant_keep"):
        subset = [row for row in train if row["counterfactual_role"] == role]
        by_role[role] = {
            "rows": len(subset),
            "surface_template": _four_fold_baseline(
                subset, lambda row: row["template_family"] + "|" + _role_sequence(row)),
            "punctuation_and_roles": _four_fold_baseline(
                subset, lambda row: _punctuation(row["state"][-1]["content"]) + "|" + _role_sequence(row)),
        }
    return {
        "status": "completed",
        "scope": "AI-authored synthetic v4 development data; no test and no human acceptance",
        "by_split": by_split,
        "counterfactual": {
            "families": len(all_rows) // 4,
            "history_dependent_rows": len(all_rows) - len(all_rows) // 4,
            "irrelevant_keep_rows": len(all_rows) // 4,
        },
        "shortcut_baselines": {
            "final_punctuation": {"family_four_fold_accuracy": _four_fold_baseline(train, lambda row: _punctuation(row["state"][-1]["content"]))},
            "role_sequence": {"family_four_fold_accuracy": _four_fold_baseline(train, _role_sequence)},
            "punctuation_and_roles": {"family_four_fold_accuracy": _four_fold_baseline(
                train, lambda row: _punctuation(row["state"][-1]["content"]) + "|" + _role_sequence(row))},
        },
        "by_counterfactual_role": by_role,
        "partition_isolation": {"ids": True, "families": True, "prompt_families": True, "rule_families": True,
                                "normalized_conversations": True, "canonical_structures": True},
        "human_review": {"pending_human": sum(row["review_status"] == "pending_human" for row in all_rows)},
        "disputes": 0,
        "test_used": False,
    }
