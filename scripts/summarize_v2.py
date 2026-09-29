"""Report the final fixed natural-scenario experiment without mixing test cohorts."""
import json
from pathlib import Path

report = json.loads(Path("reports/evaluation-v2.json").read_text())
meta = json.loads(Path("checkpoints/run-3/training_metadata.json").read_text())
steps = [json.loads(line) for line in Path("checkpoints/run-3/training_log.jsonl").read_text().splitlines()]
manifest = json.loads(Path("data-v2/manifest.json").read_text())
audit = json.loads(Path("reports/checkpoint-audit-v2.json").read_text())
trained = report["trained"]
policy = trained["policy"]

def pct(value):
    return f"{100 * value:.2f}%" if value is not None else "未启用"

lines = ["# 最终本机微调结果", "", "2026-09-28，MacBook Pro M3 Pro、18GB，PyTorch MPS，FP32。独立项目路径：`/Users/wangtao/claude_project/laya-enterprise-router`。",
    "", "**已完成实际训练、导出、重新加载和测试。可用于本机开发验证；数据是AI合成场景，尚未通过真实企业样本或领域专家验收。**",
    "", "## 数据与训练", "", "最终数据位于 `data-v2/`：516条独立编写场景，train300 / validation72 / calibration72 / newtest72。技术、运维、运营、常规/行政四领域，每域每类均衡。包含企业专有知识、公开知识、实时工具、足够提供的文本、混合请求和多轮指代。每条有label、label_reason、reason_type、state、group_id、source及split。",
    "", "这些是对真实业务问题类型的模拟，未提供或伪造真实公司制度答案，也不是实际客户对话；相似任务类别仍有相关性。测试72题仅为小型合成验证，各领域18题。中文训练与评测，不承诺英文等语言效果。",
    "", "初始基于 `convaiinnovations/laya` multilingual（固定快照55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851）。第一阶段模板测试75%，自然边界38.46%，暴露泛化不足；保留在results-v1.md。本阶段从run-2最佳权重继续，在另建自然数据上训练；旧test/challenge均未加入训练，不能把旧结果与新72题直接计算提升量。",
    "", f"冻结encoder/act_head，仅训练type_emb/head/scorer，共14,770,945参数（全模型{audit['total_parameters']:,}参数）。监督CE，不是RLCD、LoRA或全量编码器微调。lr1e-4、batch4×accum4、最多12轮、patience3、seed42。验证NLL选择epoch {meta['best_epoch']}，实际运行{len(meta['validation_history'])}轮、{meta['optimizer_steps']}优化步。温度{meta['temperature']:.2f}由独立calibration选择；没有用newtest调参。",
    "", f"新测试SHA256：`{manifest['sha256']['test']}`。训练前固定，数据审核检查全部分区与v1无完整/规范化精确重复。实际权重审计冻结{audit['frozen_tensors']}个tensor无变化；{audit['trained_changed']}/{audit['trained_tensors']}决策层tensor发生变化。",
    "", "## 同一新测试集的原始分类", "", "| 模型 | 准确率 | Macro F1 | retrieve召回 | skip精度 | clarify召回 |", "|---|---:|---:|---:|---:|---:|"]
for name, title in (("baseline", "原始基础权重"), ("trained", "最终微调权重")):
    metric = report[name]["agent_calibrated"]
    cls = metric["class_metrics"]
    lines.append(f"| {title} | {pct(metric['accuracy'])} | {metric['macro_f1']:.4f} | {pct(cls['retrieve']['recall'])} | {pct(cls['skip']['precision'])} | {pct(cls['clarify']['recall'])} |")
lines += ["", "| 领域 | 原始分类准确率 |", "|---|---:|"]
for domain, title in (("technical", "技术"), ("operations", "运维"), ("business", "运营"), ("general", "常规/行政")):
    lines.append(f"| {title} | {pct(trained['per_domain'][domain]['agent']['accuracy'])} |")
lines += ["", "补充视图：将skip和clarify都视为‘当前不检索’，只判断是否需要RAG："]
binary = {}
for name, title in (("baseline", "基础"), ("trained", "微调")):
    predictions = report[name]["predictions"]
    correct = sum((row['actual'] == 'retrieve') == (row['agent_choice'] == 'retrieve') for row in predictions)
    binary[name] = {"accuracy": correct / len(predictions), "n": len(predictions),
                    "scope": "raw retrieve vs non-retrieve; not full 3-way routing accuracy"}
    lines.append(f"- {title}：{pct(binary[name]['accuracy'])}。")
lines += ["", "二分类折叠不能说明澄清与直接处理区分正确；实际三类指标仍以表格为准。11条对象指代场景存在标签语境歧义，独立复核记录在data-v2/annotation-review.json；固定数据与标签未按预测结果改动，这也是本轮指标的限制。"]
Path("reports/routing-binary-view.json").write_text(json.dumps(binary, indent=2) + "\n")
routing = trained["deployment_routing"]
lines += ["", "## 默认开发路由策略", "", f"自动skip {'开启' if policy['enabled'] else '关闭'}；校准阈值{policy['threshold']}，最低经验精度99%、最低覆盖20条。校准合成样本并不提供生产精度保证。低置信度skip回退retrieve，clarify保留。API的model_choice是原始分类，action是策略后结果。",
    "", f"新测试策略准确率{pct(trained['deployment_policy']['accuracy'])}；自动skip {routing['auto_skip_count']}/72（覆盖{pct(routing['auto_skip_coverage'])}），skip精度{pct(routing['auto_skip_precision'])}；企业知识需求漏检{routing['missed_retrieval_count']}/24，其中误跳过{routing['retrieve_misrouted_to_skip']}；过度澄清{routing['excessive_clarify_count']}条。关闭skip也不能消除错误clarify造成的漏检。",
    "", "## 延迟与成本", "", "常驻Agent、warmup后72条短输入串行测量，包含分词/前向/解码/策略，不含模型加载、HTTP、知识库和生成答案。未验证长会话和并发。", "", "| 模型 | P50 | P95 |", "|---|---:|---:|"]
for name, title in (("baseline", "基础"), ("trained", "微调")):
    timing = report[name]["deployment_timing"]
    lines.append(f"| {title} | {timing['p50_ms']:.2f} ms | {timing['p95_ms']:.2f} ms |")
lines += ["", "模型结构没有变小；单轮计时可能受热缓存和系统状态影响，不能把延迟差异当作微调加速的因果证据。",
    "", f"最后一轮训练实测总耗时{meta['run_wall_seconds']:.1f}秒（含初始化、验证、校准、导出）；MPS allocated峰值{max(row['mps_allocated_mb'] for row in steps)/1024:.2f}GiB、driver峰值{max(row['mps_driver_mb'] for row in steps)/1024:.2f}GiB。不是整机/进程RSS峰值。完整FP32最终权重约1.29GB。前两轮训练耗时另见training-cost.json。",
    "", "没有外部收费模型API调用；电力、设备折旧、Codex会话额度未计入。RAG覆盖减少只是在此合成集上的策略行为，不代表实际业务费用节省；检索单价、生成token费用与业务流量没有测量。",
    "", "## 使用", "", "`./run.sh infer --model checkpoints/final --text '按本公司发布规范说明生产回滚审批'`",
    "", "`./run.sh serve --model checkpoints/final --device mps`，默认 `http://127.0.0.1:18082`。服务只加载一次模型，串行推理。请求格式见README。",
    "", "交付目录真实MPS HTTP联调通过，44项unit/数据检查通过。联调是接口契约验证，不是语义全绿：最终模型对‘按公司运维手册说明生产回滚步骤’原始误判skip，由策略回退retrieve；对无历史的‘那个方案能用吗’误判retrieve。详见api-smoke-final.json。测试服务已停止，按上面命令启动开发服务。",
    "", "训练及数据生成可复现，固定依赖requirements.lock.txt。完整预测/混淆矩阵/概率一致性/计时见evaluation-v2.json；标注审核见dataset-v2-audit.md；原始误分类例子见failures-v2.jsonl。当前权重不足以直接承担生产自动路由；接入企业前需收集去标识真实问题，由领域专家复核，按会话和时间独立验证，特别考察漏检、skip精度与覆盖率。"]
Path("reports/results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
rows = {row['id']: row for row in map(json.loads, Path("data-v2/test.jsonl").read_text().splitlines())}
errors = [{**rows[pred['id']], "prediction": pred} for pred in trained['predictions'] if pred['actual'] != pred['agent_choice']]
Path("reports/failures-v2.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in errors), encoding="utf-8")
print(json.dumps({"report": "reports/results.md", "raw_errors": len(errors), "policy_skip_enabled": policy['enabled']}))
