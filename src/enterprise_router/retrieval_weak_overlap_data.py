"""Weak-lexical-overlap paraphrase, cross-lingual and surface-decoy benchmark."""
from __future__ import annotations

TOPICS = {
    "technical": (
        ("容器日志保留期", "后端服务运行记录要保存多久", "How long must backend service execution records be kept?", "180 天", "180 days", "门禁通行记录保留期"),
        ("镜像签名阈值", "一个发布包至少要有几份可信签核", "How many trusted approvals are required for a release package?", "3 个签名", "3 signatures", "开源许可证审批数"),
        ("向量索引刷新间隔", "搜索用的特征库多长时间更新一次", "How often is the feature index refreshed?", "45 分钟", "45 minutes", "搜索结果缓存时间"),
        ("灰度发布窗口", "新版本先给小流量观察多久", "How long should a new release stay in limited traffic observation?", "20 分钟", "20 minutes", "全量发布观察期"),
        ("审计追踪保留量", "操作审计最多能留下多少条记录", "How many audit records can be retained?", "5000 条", "5000 records", "客服会话保存条数"),
        ("服务副本上限", "一个服务最多能开几个实例", "How many instances can one service run?", "12 个", "12 replicas", "宿主机实例配额"),
        ("缓存过期时长", "临时结果多少秒后不能用", "After how many seconds do temporary results expire?", "75 秒", "75 seconds", "页面静态资源过期时间"),
        ("令牌轮换周期", "访问令牌多久必须换一次", "How often must access tokens be rotated?", "14 天", "14 days", "密码有效期"),
    ),
    "operations": (
        ("节点心跳间隔", "机器多久报一次在线状态", "How often must a machine report liveness?", "15 秒", "15 seconds", "用户登录刷新频率"),
        ("备份保留数量", "历史备份最多留几份", "How many historical backups are retained?", "9 份", "9 copies", "本地截图保存数量"),
        ("告警静默时长", "报警关掉后多长时间不提醒", "How long are alerts suppressed?", "30 分钟", "30 minutes", "免打扰会议时长"),
        ("灾备切换阈值", "连续几次失败要切到备用系统", "How many consecutive failures trigger failover?", "4 次失败", "4 failures", "密码错误锁定次数"),
        ("证书提前轮换天数", "证书快到期时提前多少天更换", "How many days before expiry are certificates rotated?", "21 天", "21 days", "门禁卡补办提前期"),
        ("并发作业上限", "同时最多能跑多少个任务", "How many jobs may run concurrently?", "18 个", "18 jobs", "下载任务并发数"),
        ("探针超时时间", "健康检查等几秒算失败", "After how many seconds does a health check time out?", "6 秒", "6 seconds", "网页请求超时时间"),
        ("变更冻结窗口", "发布冻结期持续几个小时", "How long is the release freeze window?", "2 小时", "2 hours", "会议室封闭时长"),
    ),
    "business": (
        ("活动参与配额", "这次活动最多允许多少人参加", "How many people may join this campaign?", "600 人", "600 people", "团建报名人数"),
        ("渠道结算周期", "渠道费用隔多少个工作日结一次", "How often are channel fees settled in business days?", "10 个工作日", "10 business days", "工资发放周期"),
        ("会员积分上限", "一个会员最多能攒多少积分", "How many points can one member accumulate?", "8000 分", "8000 points", "员工绩效分数上限"),
        ("区域折扣上限", "区域价格最低可以打到几折", "What is the maximum discount allowed in a region?", "7 折", "30 percent discount", "校园优惠比例"),
        ("续约提醒提前量", "合同到期前多少天通知客户续约", "How many days before expiry are customers reminded to renew?", "28 天", "28 days", "图书续借通知期"),
        ("供应商样品数量", "每家供应商最多送多少件样品", "How many samples may each supplier provide?", "16 件", "16 items", "会议礼品领取数"),
        ("新品试销门店数", "新产品先在多少家店试卖", "How many stores will pilot the new product?", "22 家", "22 stores", "校园代销点数量"),
        ("客户召回批次", "每批最多联系多少名沉睡客户", "How many dormant customers may be contacted per batch?", "350 人", "350 people", "校友聚会通知人数"),
    ),
    "administrative": (
        ("差旅住宿上限", "出差每晚住宿最多报销多少钱", "What is the lodging reimbursement cap per night?", "520 元", "520 CNY", "市内交通补贴额度"),
        ("采购审批层级", "买东西最多要经过几层审批", "How many approval levels can a purchase require?", "4 级", "4 levels", "请假审批层级"),
        ("会议室预订提前量", "开会前最早能提前几天订房间", "How many days in advance can a meeting room be booked?", "5 天", "5 days", "场馆预约开放期"),
        ("合同用印份数", "一份合同最多能盖几个正式副本", "How many official copies of a contract may be sealed?", "6 份", "6 copies", "成绩单打印份数"),
        ("资产借用期限", "公司设备最多能借多少天", "How many days can company equipment be borrowed?", "45 天", "45 days", "图书借阅期限"),
        ("访客有效时段", "访客码一次能用几个小时", "How many hours is a visitor pass valid?", "8 小时", "8 hours", "临时停车有效时长"),
        ("档案借阅数量", "一次最多能借多少册档案", "How many archive volumes may be borrowed at once?", "11 册", "11 volumes", "教材领取册数"),
        ("培训班级容量", "一个培训班最多招多少人", "How many people can join one training class?", "32 人", "32 people", "社团招新人数"),
    ),
}


def build_weak_overlap_benchmark(cross_answer_in_english=True, version="v1"):
    if version not in ("v1", "v2"):
        raise ValueError("version must be v1 or v2")
    documents, requests = [], []
    for domain, topics in TOPICS.items():
        for index, (policy, query_zh, query_en, answer_zh, answer_en, decoy_policy) in enumerate(topics):
            family = f"weak-{domain}-{index:02d}"
            stress_type = "paraphrase_zh" if index < 4 else "cross_lingual" if index < 6 else "misleading_surface"
            english = stress_type == "cross_lingual"
            answer = (answer_en if cross_answer_in_english else answer_zh) if english else answer_zh
            base = {"domain": domain, "version_chain_id": f"{family}-versions", "answer_value": answer}
            current_content = f"虚构现行规定：{policy}为{answer}，自2026年起执行。"
            expired_content = f"虚构失效规定：{policy}为2个旧单位，已于2020年失效。"
            decoy_content = f"虚构现行规定：{decoy_policy}另有规定，自2026年起执行。"
            if stress_type == "misleading_surface":
                decoy_content += f"查询表述示例：{query_zh}"
            documents.extend([
                {**base, "document_id": f"{family}-current", "title": f"虚构{policy}规定",
                 "content": current_content, "valid_from": "2026-01-01", "valid_to": None},
                {**base, "document_id": f"{family}-expired", "title": f"虚构{policy}旧规",
                 "content": expired_content, "valid_from": "2020-01-01", "valid_to": "2020-12-31",
                 "answer_value": "2 units"},
                {**base, "document_id": f"{family}-decoy", "title": f"虚构{decoy_policy}规定",
                 "content": decoy_content, "valid_from": "2026-01-01", "valid_to": None,
                 "answer_value": "decoy"},
            ])
            requests.append({
                "id": f"{family}-r",
                "scenario_family_id": family,
                "conversation_id": family,
                "request_id": f"{family}-r",
                "split": "weak_overlap_development",
                "domain": domain,
                "gold_action": "retrieve",
                "task_clear": True,
                "requires_enterprise_knowledge": True,
                "expected_execution": "retrieve",
                "state": [{"role": "user", "content": query_en if english else query_zh}],
                "source": "AI-authored weak-lexical-overlap synthetic scenario; no customer record",
                "scenario_author": f"deterministic-weak-overlap-{version}",
                "generation_batch": f"weak-overlap-{version}-20261215",
                "version_chain_id": f"{family}-versions",
                "counterfactual_role": "history_retrieve",
                "stress_type": stress_type,
                "policy_term": policy,
                "evidence_document_ids": [f"{family}-current"],
                "reference_answer": answer,
                "clarifying_question": "",
                "direct_answer": "",
                "tool_status": "ok",
                "review_status": "pending_human",
            })
    return documents, requests
