"""Independent no-ID and misleading-ID retrieval stress scenarios."""
from __future__ import annotations

DOMAINS = {
    "technical": (
        ("容器日志保留期", "container log retention period", "180 天", "90 days"),
        ("镜像签名阈值", "image signature threshold", "3 个签名", "2 signatures"),
        ("向量索引刷新间隔", "vector index refresh interval", "45 分钟", "45 minutes"),
        ("灰度发布窗口", "canary release window", "20 分钟", "20 minutes"),
        ("审计追踪保留量", "audit trail retention", "5000 条", "5000 records"),
        ("服务副本上限", "service replica limit", "12 个", "12 replicas"),
        ("缓存过期时长", "cache expiry duration", "75 秒", "75 seconds"),
        ("令牌轮换周期", "token rotation period", "14 天", "14 days"),
    ),
    "operations": (
        ("节点心跳间隔", "node heartbeat interval", "15 秒", "15 seconds"),
        ("备份保留数量", "backup retention count", "9 份", "9 copies"),
        ("告警静默时长", "alert silence duration", "30 分钟", "30 minutes"),
        ("灾备切换阈值", "disaster recovery failover threshold", "4 次失败", "4 failures"),
        ("证书提前轮换天数", "certificate rotation lead time", "21 天", "21 days"),
        ("并发作业上限", "concurrent job limit", "18 个", "18 jobs"),
        ("探针超时时间", "probe timeout", "6 秒", "6 seconds"),
        ("变更冻结窗口", "change freeze window", "2 小时", "2 hours"),
    ),
    "business": (
        ("活动参与配额", "campaign participation quota", "600 人", "600 people"),
        ("渠道结算周期", "channel settlement cycle", "10 个工作日", "10 business days"),
        ("会员积分上限", "member points limit", "8000 分", "8000 points"),
        ("区域折扣上限", "regional discount limit", "7 折", "30 percent discount"),
        ("续约提醒提前量", "renewal reminder lead time", "28 天", "28 days"),
        ("供应商样品数量", "supplier sample count", "16 件", "16 items"),
        ("新品试销门店数", "pilot store count", "22 家", "22 stores"),
        ("客户召回批次", "customer recall batch size", "350 人", "350 people"),
    ),
    "administrative": (
        ("差旅住宿上限", "business travel lodging cap", "520 元", "520 CNY"),
        ("采购审批层级", "procurement approval levels", "4 级", "4 levels"),
        ("会议室预订提前量", "meeting room booking lead time", "5 天", "5 days"),
        ("合同用印份数", "contract seal copy count", "6 份", "6 copies"),
        ("资产借用期限", "asset loan period", "45 天", "45 days"),
        ("访客有效时段", "visitor access duration", "8 小时", "8 hours"),
        ("档案借阅数量", "archive borrowing limit", "11 册", "11 volumes"),
        ("培训班级容量", "training class capacity", "32 人", "32 people"),
    ),
}


def build_stress_benchmark():
    documents, requests = [], []
    for domain, topics in DOMAINS.items():
        for index, (topic, english_topic, answer_value, english_answer) in enumerate(topics):
            family = f"stress-{domain}-{index:02d}"
            object_id = f"ST-{domain[:2].upper()}-{index:02d}"
            wrong_id = f"ST-{domain[:2].upper()}-{(index + 1) % len(topics):02d}"
            stress_type = "no_id" if index < 4 else "misleading_id" if index < 6 else "english_no_id"
            english = stress_type == "english_no_id"
            title = f"虚构{topic}规定" if not english else f"Fictional {english_topic} policy"
            current_content = (
                f"Fictional effective policy: the {english_topic} is {english_answer}; "
                f"valid during 2026. Target {object_id}." if english else
                f"虚构现行规定：{topic}为{answer_value}，适用于2026年，目标{object_id}。"
            )
            expired_content = (
                f"Fictional expired policy: the {english_topic} was 2 units; expired in 2020. Target {object_id}."
                if english else f"虚构失效规定：{topic}为2个旧单位，已于2020年失效，目标{object_id}。"
            )
            base = {
                "domain": domain,
                "title": title,
                "version_chain_id": f"{family}-versions",
                "answer_value": english_answer if english else answer_value,
            }
            documents.extend([
                {**base, "document_id": f"{family}-current", "content": current_content,
                 "valid_from": "2026-01-01", "valid_to": None},
                {**base, "document_id": f"{family}-expired", "content": expired_content,
                 "valid_from": "2020-01-01", "valid_to": "2020-12-31", "answer_value": "2 units"},
            ])
            if english:
                history = f"Please check the currently effective internal policy for the {english_topic}."
            elif stress_type == "misleading_id":
                history = f"前文误写了{wrong_id}，该编号与本次事项无关；请查{topic}现行规定。"
            else:
                history = f"请查{topic}当前生效的内部规定，并给出准确数值。"
            requests.append({
                "id": f"{family}-r",
                "scenario_family_id": family,
                "conversation_id": family,
                "request_id": f"{family}-r",
                "split": "stress_development",
                "domain": domain,
                "gold_action": "retrieve",
                "task_clear": True,
                "requires_enterprise_knowledge": True,
                "expected_execution": "retrieve",
                "state": [{"role": "user", "content": history}],
                "source": "AI-authored independent retrieval stress scenario; no customer record",
                "scenario_author": "deterministic-retrieval-stress-v1",
                "generation_batch": "retrieval-stress-v1-20261215",
                "version_chain_id": f"{family}-versions",
                "counterfactual_role": "history_retrieve",
                "stress_type": stress_type,
                "target_object_id": object_id,
                "misleading_object_id": wrong_id if stress_type == "misleading_id" else None,
                "evidence_document_ids": [f"{family}-current"],
                "reference_answer": english_answer if english else answer_value,
                "clarifying_question": "",
                "direct_answer": "",
                "tool_status": "ok",
                "review_status": "pending_human",
            })
    return documents, requests
