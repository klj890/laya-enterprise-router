## Strengths

- **V2 数值、版本和正文口径一致。** `src/enterprise_router/retrieval_weak_overlap_data.py:48-50,87-88` 显式区分 V1/V2 作者与批次；修正后设计审计记录 V2 mean cosine 为 **0.025727310630401685**（`WEAK-OVERLAP-DESIGN-AUDIT-V2-CORRECTED/result.json:25-45`），V1 **0.040265679571036946** 独立保留。未发现正文或标签被改写的新证据。
- **开发选择边界明确。** `reports/thesis-experiments/PROTOCOL/protocol.json:113` 和 `reports/thesis-next-stage-summary.md:74` 均明确原始 RAG evaluation 与压力面板属于开发选择/假设生成证据，且 tune 包括检索方法选择。
- **history-only 静态实现未发现基线泄漏。**
  - `history_baselines.py:21-23` 的 history-only 仅连接 `state[:-1]`，末轮未混入。
  - `run_thesis_history_baseline.py:35-47` 只读取 train 进行拟合，validation/calibration 仅预测和评分。
  - IDF、类别质心均来自拟合行；`:59-73` 的归一化质心计算合理，`:86` 在平票时按 `LABELS` 顺序选择 retrieve。
  - 保存结果与给定数值一致：validation final-only **0.28125/all4 0**、history-only **0.875/0.60**、full-state **0.86875/0.575**；calibration history-only **0.825/0.45**。E1/E2/E3 all4 也分别为 **0.0333/0.0417/0.0958**。
- **递归清单的当前落盘状态良好。** `thesis_evidence.py:88-103` 递归覆盖文件并排除 manifest 自身；审计保留核心四件套要求并验证所有列出哈希。当前 history manifest 已覆盖六个预测文件。已保存回归记录为 **739 ran / 736 passed / 3 skipped，无失败、错误或保留输入访问**，审计记录覆盖 **107** 个目录。
- **PERFORMANCE-V4 已存在且原始样本基本完整。** 七个模型均有 16 个 warm 样本及并发 1/4/8 各 32 个样本。`run_thesis_performance.py:59-72` 正确计算 `queue=total-inside`，推理路径在计时结束前同步设备；原始 `total_seconds` 足以重算 warm 和并发 P95，已有 warm P95 内部重算通过记录。

## Declined to judge

- 本次为**独立静态只读评审**：未执行单元测试、复现脚本、哈希重算程序或性能脚本，未启动训练/MPS。
- 因此，739 项回归和 107 目录审计仅确认其**已保存记录及内部一致性**，不声称本次独立执行通过。
- 未读取 `data-v3/test.jsonl`、challenge 或其他封存内容；不判断最终校准、最终验收或真实企业语义有效性。
- 性能数值是否代表其他机器或生产流量不在本次判断范围内。

## P0

无。未发现会直接推翻当前核心数值、造成 history/calibration 泄漏或误读封存测试的 P0 问题。

## P1

### 1. history 复现脚本会在预测明细落盘前生成 manifest

**证据：** `scripts/run_thesis_history_baseline.py:86-90` 先调用 `write_experiment`，随后才创建 `runs/` 并写六个预测文件，且未再调用 `refresh_manifest`。

**影响：** 当前正式目录因后续 INPUT-FREEZE 全量刷新而覆盖了预测文件，但单独执行其 `reproduce.sh` 得到的 REPLAY 目录只会拥有核心四件套哈希。新增或篡改预测明细可不被该 REPLAY manifest 覆盖，不满足“所有输出落盘后生成清单”的复现约定。

**修复建议：** 先写全部预测，再调用 `write_experiment` 后立即 `refresh_manifest(output)`；增加脚本级测试，断言复现产物的 manifest 包含全部六个 `runs/*.jsonl`。

### 2. 并发性能样本把并发级别误写成测量轮次

**证据：**
- `scripts/run_thesis_performance.py:108-109`、`:167-168` 调用 `raw_sample(..., "concurrency", level)`。
- 因而 `PERFORMANCE-V4/result.json:503-504` 将 level 4 样本写为 `"round": 4`，`:793-794` 将 level 8 写为 `"round": 8`，但每个 level 实际只执行一次 `executor.map`。

**影响：** 原始时延值和 P95 未因此失真，但样本元数据虚假表示存在第 4/8 轮，无法正确区分“并发级别”和“重复测量轮次”，不符合计划中的 round schema。

**修复建议：** 单轮测量统一写 `round=1`，另存 `level`；若未来重复测量，则使用独立循环计数。修正后重新生成 PERFORMANCE-V4 及 manifest，并添加覆盖实际 `_measure_*` 样本语义的测试，而不只测试 `raw_sample` helper。

### 3. ENSEMBLE 输入冻结遗漏实际读取的六个 validation 预测文件

**证据：**
- `scripts/run_thesis_ensemble_evaluation.py:55-61` 直接从 `V4-STRUCTURE-V3` 和 `V4-UNFREEZE-V3` 读取三种子预测，用于 validation 集成结果。
- `scripts/freeze_thesis_research_inputs.py:62-69` 的 ENSEMBLE `input_artifacts` 仅记录 calibration、RAG manifest、checkpoint 和单臂校准结果，没有这些预测文件哈希；当前 `ENSEMBLE-V1/protocol.json:32-75` 同样缺失。

**影响：** 这些预测变化会改变 ENSEMBLE validation summary，而其冻结协议中的输入身份可以保持不变。源实验自身 manifest 的递归哈希提供了部分间接保护，因此这不是当前数值不一致，但 ENSEMBLE 的输入冻结仍不完整。

**修复建议：** 将六个 prediction 文件的路径和 SHA-256 加入 `input_artifacts.validation_predictions`，刷新 ENSEMBLE/INPUT-FREEZE 清单；复现或冻结时实际校验这些哈希。

## P2

### 主文档尚未承接本阶段 history-only 结论

**证据：** `README.md:5-15` 仍只有弱重合和检索/集成阶段；`reports/thesis-topic-analysis.md:479-485` 在弱重合章节结束，没有本阶段入口。独立总结和 `progress.json` 已更新。

**影响：** 主文档读者不易发现新的表面基线及其对既有模型解释的限制，计划 Task 5 的文档同步未完全落实。

**修复建议：** 在 README 和主题分析中增加本阶段链接、关键数值及“不能据此推断模型内部机制或独立语义能力”的限制。同步更新台账中 Task 4/5 的最终状态。

## Assessment

**修复后可合并。**

核心 V2 数值、开发选择口径、history-only 拟合边界和性能原始时延未发现新的实质性数值矛盾或基线泄漏。需要修复的是三项 P1 证据链问题：**history 独立复现清单、性能 round 元数据、ENSEMBLE validation 输入哈希**。这些修复不改变现有研究结论，但完成前不宜宣称复现与输入冻结已完全闭环。