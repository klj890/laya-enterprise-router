"""Labelled, scenario-group-isolated synthetic routing corpus.

No factual enterprise answers are fabricated. Labels describe source needs,
not whether a particular tenant owns a matching document. Variants are NOT
independent conversations from real users; family is the split unit.
"""
import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

CATALOG = {
    "technical": {
        "retrieve": [
            "依据公司产品手册说明企业版 SSO 的开通条件。",
            "查询内部 API 文档，解释客户接入签名的字段和顺序。",
            "按照内部研发规范说明数据库迁移审批流程。",
            "查本公司 SDK 兼容矩阵，说明 Python 3.13 是否受支持。",
            "对照公司的架构决策记录，解释为什么采用事件总线。",
            "请从内部知识库找出产品错误码 AC309 的处理方法。",
            "按产品授权说明比较旗舰版与标准版允许的功能。",
            "根据公司接口版本政策，制定旧版本 API 的迁移计划。",
        ],
        "skip": [
            "解释一般 OAuth2 授权码流程，不涉及公司的产品约定。",
            "写一个 Python 函数，去掉列表中重复的元素。",
            "根据给定日志分析一般原因：socket timeout after 30 seconds。",
            "把给定公司 API 文档句子翻译成英文：请求需要携带令牌。",
            "仅总结所给产品说明：基础版支持导出，专业版支持自动任务。",
            "解释数据库事务隔离级别，不补充企业内部规则。",
            "将内部错误码表原文‘AC309 表示签名过期’改写成客服易懂的话。",
            "比较通用消息队列和同步 HTTP 的优缺点，不使用内部架构资料。",
        ],
        "clarify": ["这个接口是怎么回事？", "它支持那个版本吗？", "照刚才的方式改一下。", "另一个方案行不行？"],
    },
    "operations": {
        "retrieve": [
            "按照内部值班手册说明 P1 告警的升级联系流程。",
            "对照公司容量规范和当前 CPU 指标，给出扩容建议。",
            "读取最新 Pod 日志，并结合内部运行手册诊断报错。",
            "根据公司的备份制度解释恢复演练的频率和验收标准。",
            "查内部知识库中上一次支付超时事故的根因和改进措施。",
            "依据公司发布规范，说明生产回滚需要哪些审批。",
            "对照内部网络白名单文档，检查应用应允许的出站域名。",
            "根据专有部署手册，说明数据平台的证书轮换步骤。",
        ],
        "skip": [
            "获取当前 Kubernetes 集群的 Pod 状态列表。",
            "读取最近五分钟 nginx 错误日志并列出错误数量。",
            "解释通用的 OOMKilled 原因和排查步骤。",
            "查询现在 node-03 的 CPU 使用率。",
            "仅总结给定内部手册段落：先排查 DNS，再检查端口连通性。",
            "把公司给定告警文本翻译成英文：磁盘空间不足。",
            "设计通用的 Linux 日志轮转策略，不查公司规范。",
            "依据已给指标计算内存占用比例：已用 6GB，总量 8GB。",
        ],
        "clarify": ["那个服务怎么又挂了？", "帮我看看之前那台。", "按上面说的回滚吧。", "那个指标正常吗？"],
    },
    "business": {
        "retrieve": [
            "根据公司会员运营政策，说明积分兑换的限制。",
            "查内部促销规则，确认优惠券是否可以与渠道折扣叠加。",
            "按照本企业客户服务规范，说明退款工单的审批要求。",
            "对照公司定价手册和今天的竞品价格制定报价建议。",
            "查询内部品牌规范，说明活动海报可使用哪些品牌色。",
            "查公司历史活动复盘文档，分析上一轮投放的经验。",
            "根据内部商品上架流程，列出运营审核的必备材料。",
            "按照内部客户分层制度，制定大客户续费跟进方案。",
        ],
        "skip": [
            "写一段通用的新品发布宣传文案，不涉及公司的具体权益。",
            "仅润色给定优惠券规则：满一百减十，每人限领一张。",
            "解释一般 A/B 测试应该如何设计。",
            "按所给数据计算转化率：访问 1000 次，成交 25 单。",
            "查询今天商品 SKU-03 的实际库存。",
            "把所给公司客服回复翻译成英语：我们将在两天内处理。",
            "拟一份通用的社交媒体内容日历，不引用企业内部政策。",
            "仅整理给定活动复盘：点击率上升，但成本也上升。",
        ],
        "clarify": ["那个活动还可以吗？", "再给客户发那个。", "按之前的价格来。", "他还能享受那个优惠吗？"],
    },
    "general": {
        "retrieve": [
            "查公司差旅制度，说明酒店住宿的报销标准。",
            "根据员工手册，说明试用期请假的审批步骤。",
            "按照内部采购制度，说明供应商准入需要哪些材料。",
            "查询公司信息安全规范，说明外部分享文件的要求。",
            "依据企业培训政策，解释考试费用是否可以报销。",
            "查内部费用管理文档，解释部门预算调整流程。",
            "根据公司办公室管理制度，说明访客登记要求。",
            "按内部劳动保障政策，解释员工福利的领取条件。",
        ],
        "skip": [
            "你好，很高兴认识你。",
            "谢谢你刚才的帮助，再见。",
            "把‘我们明天下午开会’翻译成英文。",
            "将‘立即交材料’改写得更礼貌。",
            "解释光合作用的基本原理。",
            "查询今天广州的天气。",
            "仅总结给定公司差旅规定：市内交通按实际发生金额报销。",
            "依据已给会议纪要列出待办事项：小李写文档，小王安排测试。",
        ],
        "clarify": ["继续吧。", "那个额度是多少？", "帮我处理一下这个。", "能换成另一个吗？"],
    },
}

PREFIXES = ["", "请帮我：", "我想了解：", "麻烦处理这个请求：", "你好，", "现在的任务是：", "想请教一下：", "请看这个需求：", "需要你协助：", "我的问题是："]
SUFFIXES = ["", "请简要回答。"]
REASONS = {
    "retrieve": "请求明确依赖企业专有制度、产品或历史知识；实时数据需求不消除知识库依赖。",
    "skip": "任务只涉及公开知识、实时工具或已经给出的完整文本；出现企业词汇不代表需要检索。",
    "clarify": "缺少可解析的任务或指代对象，历史不补足；应澄清而不是猜测知识来源。",
}


def build(output: Path, seed: int = 42) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    rows = []
    for domain, labels in CATALOG.items():
        for label, prompts in labels.items():
            families = list(enumerate(prompts))
            rng.shuffle(families)
            split_names = (["train"] * 5 + ["validation", "calibration", "test"]
                           if len(prompts) == 8 else ["train", "validation", "calibration", "test"])
            for (index, prompt), split in zip(families, split_names):
                group = f"{domain}-{label}-{index:02d}"
                for variant, (prefix, suffix) in enumerate((p,s) for p in PREFIXES for s in SUFFIXES):
                    state = [{"role":"user", "content": prefix + prompt + suffix}]
                    # Same family remains in one split, including contextual variants.
                    if variant >= 12 and label != "clarify":
                        state = [{"role":"user", "content": prompt},
                                 {"role":"assistant", "content":"你希望继续处理这个任务吗？"},
                                 {"role":"user", "content": ["是的，请继续。", "请按这个要求处理。", "继续回答刚才的问题。", "对，请接着说。"][variant % 4]}]
                    if variant >= 12 and label == "clarify":
                        state = [{"role":"assistant", "content":"我可以帮你处理任务，请说明具体对象。"},
                                 {"role":"user", "content": prefix + prompt + suffix}]
                    rows.append({"id":f"{group}-{variant:02d}","domain":domain,"label":label,
                                 "state":state,"group_id":group,"split":split,
                                 "source":"scenario_synthetic_v1", "label_reason":REASONS[label],
                                 "annotation":"rule_specified_and_scenario_authored_not_real_customer"})
    # Contextual variants intentionally collapse surface variants; remove duplicates
    # rather than counting repeated text as extra evidence.
    seen = set()
    unique = []
    for row in rows:
        key=json.dumps(row["state"],ensure_ascii=False,sort_keys=True)
        if key not in seen:
            seen.add(key); unique.append(row)
    rng.shuffle(unique)
    for split in ["train","validation","calibration","test"]:
        selected=[row for row in unique if row["split"]==split]
        (output / f"{split}.jsonl").write_text("".join(json.dumps(row,ensure_ascii=False)+"\n" for row in selected))
    manifest={"seed":seed,"synthetic":True,"real_customer_rows":0,
              "rows":len(unique),"scenario_families":80,
              "split_counts":dict(Counter(row["split"] for row in unique)),
              "distribution": {split:dict(Counter(f"{r['domain']}:{r['label']}" for r in unique if r["split"]==split))
                               for split in ["train","validation","calibration","test"]},
              "limitations":["Template variants are correlated, not independent user observations.",
                              "Family-disjoint synthetic evaluation does not establish production accuracy.",
                              "No company facts or customer messages are included."]}
    manifest["sha256"]={split:hashlib.sha256((output/f"{split}.jsonl").read_bytes()).hexdigest()
                        for split in ["train","validation","calibration","test"]}
    (output/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    return manifest


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=Path("data"))
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    print(json.dumps(build(args.output,args.seed),ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
