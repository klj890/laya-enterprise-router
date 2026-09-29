"""Create a concise Markdown result and inspectable error corpus from saved evaluation."""
import json
from pathlib import Path

root = Path(".")
test = json.loads((root / "reports/evaluation.json").read_text())
challenge = json.loads((root / "reports/challenge-evaluation.json").read_text())
cost = json.loads((root / "reports/training-cost.json").read_text())
metadata = json.loads((root / "checkpoints/run-2/training_metadata.json").read_text())

def pct(value):
    return f"{value * 100:.2f}%" if value is not None else "未启用"

lines = ["# 本机微调结果", "", "日期：2026-09-28。独立项目 `laya-enterprise-router`，M3 Pro / 18GB / MPS / FP32。",
    "", "**已实际训练、保存并重新加载验证。指标来自合成场景，不能称企业生产准确率。**",
    "", "## 数据与方法", "", "1,344 条 AI 协助设计、规则标注及独立代理审核的合成记录，80 场景家族；技术、运维、运营、常规/行政四领域。train 720 / validation 208 / calibration 208 / test 208。另有52条独立编写的边界诊断数据。无真实客户记录、无企业领域专家验收。",
    "", "仅训练 type_emb/head/scorer（14,770,945 参数），encoder/act_head 冻结；监督交叉熵，不是 RLCD 或全量微调。共两轮实验，验证NLL选择run-2第8个epoch；run-2实际跑11轮后早停。温度由独立calibration拟合，测试/挑战数据不参与调参。",
    "", "## 原始 Agent 分类", "", "| 数据 | 模型 | 准确率 | Macro F1 | retrieve召回 | skip精度 | clarify召回 |", "|---|---|---:|---:|---:|---:|---:|"]
for dataset, report in (("测试208条", test), ("边界52条", challenge)):
    for name, title in (("baseline", "基础权重"), ("trained", "微调权重")):
        m = report[name]["agent_calibrated"]
        c = m["class_metrics"]
        lines.append(f"| {dataset} | {title} | {pct(m['accuracy'])} | {m['macro_f1']:.4f} | {pct(c['retrieve']['recall'])} | {pct(c['skip']['precision'])} | {pct(c['clarify']['recall'])} |")
lines += ["", "### 微调模型各领域原始准确率", "", "| 领域 | 测试 | 边界诊断 |", "|---|---:|---:|"]
for domain, title in (("technical", "技术"), ("operations", "运维"), ("business", "运营"), ("general", "常规/行政")):
    lines.append(f"| {title} | {pct(test['trained']['per_domain'][domain]['agent']['accuracy'])} | {pct(challenge['trained']['per_domain'][domain]['agent']['accuracy'])} |")
lines += ["", "## 默认路由策略", "", "校准集上99%经验skip精度仅能覆盖1条，证据太少。加入最小20条覆盖要求后，自动skip关闭；原始skip统一回退retrieve。该要求仍不是统计保证。`model_choice`保留原始预测；`action`是策略后结果。clarify预测仍可能造成漏检，不能认为关闭skip消除了所有风险。",
    "", "| 数据 | 策略准确率 | 自动skip数 | retrieve漏检数 | retrieve误跳过数 | 过度澄清数 |", "|---|---:|---:|---:|---:|---:|"]
for dataset, report in (("测试", test), ("边界", challenge)):
    m, r = report['trained']['deployment_policy'], report['trained']['deployment_routing']
    lines.append(f"| {dataset} | {pct(m['accuracy'])} | {r['auto_skip_count']} | {r['missed_retrieval_count']} | {r['retrieve_misrouted_to_skip']} | {r['excessive_clarify_count']} |")
lines += ["", "## 速度与成本", "", "以下是208条短输入串行请求、warmup后Agent分词/前向/解码/策略延迟，排除权重加载、HTTP、检索和答案生成。未测试长会话/并发性能。", "", "| 模型 | P50 | P95 |", "|---|---:|---:|"]
for name, title in (("baseline", "基础权重"), ("trained", "微调权重")):
    timing = test[name]['deployment_timing']
    lines.append(f"| {title} | {timing['p50_ms']:.2f} ms | {timing['p95_ms']:.2f} ms |")
lines += ["", "| 训练 | 约耗时* | 优化步 | MPS allocated峰值 | MPS driver峰值 |", "|---|---:|---:|---:|---:|"]
for name, item in cost.items():
    lines.append(f"| {name} | {item['pipeline_seconds_approx']:.1f} s | {item['optimizer_steps']} | {item['max_mps_allocated_mb']/1024:.2f} GiB | {item['max_mps_driver_mb']/1024:.2f} GiB |")
lines += ["", "*从console日志创建到权重导出文件时间估算，包括初始化、验证及首次校准，不含后续重新校准；优化步累计时间另见training-cost.json。MPS内存不是整个进程RSS，也不是整机内存峰值。导出FP32权重约1.29GB。",
    "", "本轮API调用费为0；电力与折旧未测量。冻结编码器降低训练开销，但推理仍运行完整322M参数模型。当前默认策略自动skip覆盖为0，**不能宣称已经节省RAG请求成本**。不改变知识库检索和生成模型费用。",
    "", "## 结论与使用范围", "", "该权重和数据可用于本机开发、错误分析和下一轮数据迭代；当前校准尚不能支持可靠自动skip。必须用真实、去标识、按会话/时间隔离的企业问题进一步验证，尤其隐含企业语境、多轮、提供文本的负样本和实时/知识混合请求。模板相关性及训练/测试类别比例差异限制本轮泛化解释。",
    "", "完整概率、混淆矩阵、各类指标及每条预测见evaluation.json与challenge-evaluation.json；数据审核见dataset-audit.md；实际冻结权重一致性见checkpoint-audit.json。错误样例已提取到failures.jsonl，下一轮补数据应建立新的未见测试集，不能把本轮测试题加入训练后继续称其独立测试。"]
(root / "reports/results-v1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
failures = []
for split, report in (("test", test), ("challenge", challenge)):
    rows = {row['id']: row for row in map(json.loads, (root / f"data/{split}.jsonl").read_text().splitlines())}
    for prediction in report['trained']['predictions']:
        if prediction['actual'] != prediction['agent_choice']:
            failures.append({**rows[prediction['id']], "prediction": prediction})
(root / "reports/failures.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in failures), encoding="utf-8")
print(json.dumps({"report": "reports/results-v1.md", "raw_errors": len(failures)}))
