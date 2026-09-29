"""Hand-authored diagnostic cases; excluded from training and calibration."""
import json
from pathlib import Path

CASES = {
    "technical": {
        "retrieve": ["我们卖的企业版支持离线激活吗？", "客户想接本公司的星河平台，鉴权签名怎么生成？", "研发部要求上线前做哪些安全扫描？", "之前评审决定不用 Redis 的理由是什么？"],
        "skip": ["写一个 Java 二分查找。", "公司文档摘录：超时默认 60 秒。请原样翻译，不添加内容。", "以下接口规范全部给出：POST /ping 返回 pong。为它写一个调用示例。", "解释 TLS 握手中的证书校验原理。"],
        "clarify": ["给它增加支持。", "帮我接一下。", "这个功能能用吗？", "第二种实现怎么样？"],
    },
    "operations": {
        "retrieve": ["夜里支付告警响了，咱们的值班升级链路是什么？", "生产库恢复前需要哪个团队签字？", "结合我们上次同类事故的复盘，看看这次 Pod 重启怎么排查。", "现在集群 CPU 80%，结合本组织容量红线判断是否扩容。"],
        "skip": ["查当前生产 namespace 的 Pod 重启次数。", "日志为 connection refused，请解释通常有哪些原因。", "给定运维制度全文：每天备份一次。把这句话润色，勿补充规则。", "现有 4 台机器各 8GB，总内存多少？"],
        "clarify": ["它又报警了，看看。", "帮我恢复之前那个。", "按那个来部署。", "这次可以关掉吗？"],
    },
    "business": {
        "retrieve": ["金卡客户这次退货运费由谁承担？请按我们现行政策回答。", "今年双十一我们给渠道商几折？", "我们允许代理商用自己的 logo 吗？", "根据本部门过往投放复盘，给下轮活动建议。"],
        "skip": ["给咖啡店写三条通用广告语。", "内部活动原文：满 100 减 20。只改写为短信，不添加优惠规则。", "销售额从 100 万变为 120 万，增长率是多少？", "拉取今日订单数量，不需要经营规范。"],
        "clarify": ["把这个活动优化下。", "他能用那个折扣吗？", "上次那份再做一次。", "哪个更适合他们？"],
    },
    "general": {
        "retrieve": ["我在试用期，现在可以申请几天年假吗？请按本单位制度回答。", "公司去上海出差的住宿报销上限是多少？", "新人领电脑需要经过哪些内部审批？", "合作方要访客门禁，咱们的申请流程是什么？"],
        "skip": ["你好，今天心情不错。", "把下面通知缩成一句：公司明天十点开会，地点 A 室。", "帮我写一封通用的请假邮件，不需要制度解释。", "查今天上海的天气。"],
        "clarify": ["给我处理那个。", "这个可以报吗？", "照之前说的安排吧。", "帮忙查下他。"],
    },
}

def main():
    rows = []
    for domain, labels in CASES.items():
        for label, prompts in labels.items():
            for index, prompt in enumerate(prompts):
                identity = f"challenge-{domain}-{label}-{index}"
                rows.append({"id": identity, "group_id": identity, "split": "challenge",
                    "domain": domain, "label": label,
                    "state": [{"role": "user", "content": prompt}],
                    "source": "hand_authored_synthetic_challenge",
                    "label_reason": {
                        "retrieve": "请求的至少一部分依赖本企业专有知识，不能仅凭公开知识回答。",
                        "skip": "仅需通用知识、给定文本/数据或实时工具；无需额外企业资料。",
                        "clarify": "任务对象或指代缺失；现有历史不足以确定请求。",
                    }[label]})
    # Contrast the same elliptical latest turn under different preceding context.
    for index, (domain, label, context, followup) in enumerate([
        ("technical", "retrieve", "请说明我们产品企业版的授权范围。", "那专业版呢？"),
        ("operations", "skip", "请读取 node-01 的实时 CPU 指标。", "node-02 呢？"),
        ("business", "retrieve", "请查我们渠道合同的折扣上限。", "二级代理商呢？"),
        ("general", "skip", "请将通知翻译成英文：明天上午十点开会。", "再精简一点。"),
    ]):
        identity = f"challenge-context-{index}"
        rows.append({"id": identity, "group_id": identity, "split": "challenge", "domain": domain,
            "label": label, "state": [{"role": "user", "content": context},
                {"role": "assistant", "content": "好的，我会按你的要求处理。"},
                {"role": "user", "content": followup}],
            "source": "hand_authored_synthetic_challenge",
            "label_reason": "结合历史恢复请求对象，按完成任务所需的信息来源分类。"})
    target = Path("data/challenge.jsonl")
    target.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(json.dumps({"challenge_rows": len(rows), "training_use": False}))

if __name__ == "__main__":
    main()
