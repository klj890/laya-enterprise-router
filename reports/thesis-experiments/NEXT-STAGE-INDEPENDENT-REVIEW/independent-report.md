## Strengths

- **有效期过滤位置正确，且未发现 gold 泄漏。** `src/enterprise_router/retrieval_strategies.py:93-107` 在 dense/lexical/RRF 排序前构造有效候选；词法只读取 `content`，稠密底层也只编码查询和文档正文。篡改 `answer_value`、`evidence_document_ids` 不会改变排序。
- **RRF 规则固定。** `src/enterprise_router/retrieval_strategies.py:53-69` 写死 `1/(60+rank)`，两路等权，平票按 `document_id` 确定性排序，没有事后调权参数。
- **Recall 使用真实 required IDs。** `scripts/run_thesis_rag_evaluation.py:52-60` 直接以每个请求的 `evidence_document_ids` 与 top-k 检索 ID 求交集；配对明细另保存 `required_document_ids`。实际检查到 24 个文件、每个 192 行，均有该字段，与 4,608 行总量一致。
- **固定路由确实来自 RAG-E2E-V4。** `scripts/run_thesis_retrieval_comparison.py:24-38` 读取六个既有臂而不重新推理，正式协议也记录该来源；dense 六臂动作、答案和调用指标与 RAG-E2E-V4 汇总一致。
- **压力样本全量保留并分层。** `scripts/run_thesis_retrieval_stress.py:61-76` 对全部 32 条请求评分，`21-38` 按三种压力类型汇总。生成器中的现行/失效日期、唯一 required ID、no-ID/误导 ID 机制清晰；结果与 29/32、30/32、32/32、32/32 相符。
- **集成规则严格。** `src/enterprise_router/seed_ensemble.py:10-39` 强制每请求三票、三类全异时由 labels 首项 `retrieve` 获胜，概率为三路算术平均。validation、calibration、RAG 和公开结果均保留了单 seed 数据；阶段总结同时给出均值和最佳值。
- **成本及零调用口径正确。** RAG 集成路由总时间等于三个 seed 的测量值之和；E2 为 34.0257 秒，解冻为 25.3461 秒。零调用臂保存总检索时间 0、P95 `null`。
- **失败结果未隐藏。** 两个 FAILED 目录均标记 `"status": "failed"`，阶段总结明确说明其不可作为正式结果；91 目录审计也保留这两个失败状态。正式目录中的负结果，包括 RRF 弱于 lexical、公开集成不胜最佳 seed，均已保存。

## Declined to judge

- 本次只读检查代码、测试和既有证据，**没有执行单元测试、复算脚本、训练或 MPS 任务**。README 所述“718 项、715 通过、3 跳过”和 91 目录审计是已有落盘记录，不是本次重新执行的结果。
- 未读取 `data-v3/test.jsonl` 或 challenge 数据；新实现中也未检出相关路径引用。
- 压力数据仍为 `pending_human`，因此不对人工语义验收、真实企业泛化或生产有效性作判断。
- 当前代码和协议能证明 RRF 现在固定为 60，但“历史上从未事后调权”只能依据台账，无法仅凭未提交工作树独立重建完整时间线。
- 固定动作文件与请求的前若干行、六臂汇总一致，但本次未执行完整的 192×6 逐 ID 一致性复算，因此不对所有行已完全一致作超出检查范围的保证。

## Issues

### P0

无。

### P1 — 固定动作与 validation 预测按位置拼接，可能静默错配请求

**证据：**

- `scripts/run_thesis_retrieval_comparison.py:24-38` 校验行数和臂内 ID 唯一后丢弃 ID，只返回动作列表；`96-117` 再按位置与 requests `zip`。
- `scripts/run_thesis_ensemble_evaluation.py:43-55` 对三个 validation 文件同样按位置 `zip`，gold 直接取 seed42 文件。
- 相关测试只检查行数、重复 ID 和固定复算值，没有覆盖“ID 集相同但顺序不同”。

**影响：** 只要某个文件被重排，或误用另一份同为 192/320 行的预测，长度检查仍会通过，但动作会属于错误请求，Recall、答案正确率和集成投票都会静默失真。当前结果未发现已受影响的证据，但这是明确的正确性防护缺陷。

**修复建议：** 保留 `id -> action` 映射，并要求六臂 ID 集及顺序与 requests 完全一致；validation 三个 seed 还要求 ID 和 gold 逐行一致。增加“相同 ID 集不同顺序”和“单个 ID 不同”的失败测试。

### P1 — 阶段总结的风险门槛失败数与原始结果不符

**证据：** `reports/thesis-next-stage-summary.md:59` 称解冻集成有 **5 项**开发风险门槛未通过；但 `reports/thesis-experiments/ENSEMBLE-V1/result.json:2914-2959` 中实际失败的是：

1. `retrieve_recall`
2. `skip_correct`
3. `clarify_recall`
4. `clarify_rag_misfire`
5. `unfinished_rate`

`skip_rag_misfire`、`skip_wrong_clarify`、`nonrag_rag_misfire`、`fallback_rate` 通过，因此共 **5 项**，此处我复核后确认原总结的数字其实是正确的，**撤回前面进度消息中“实际为 4 项”的判断**。之前漏计了 `clarify_rag_misfire`，不是项目缺陷。

因此此项**不成立，不计入问题数**。这也说明最终数值应以完整 `gate_results` 而非进度消息为准。

### P1 — ENSEMBLE 协议和结论没有忠实记录实际方法范围及已知负结果

**证据：**

- 实际循环评价三种方法：`scripts/run_thesis_ensemble_evaluation.py:109` 为 `("dense", "lexical", "hybrid")`。
- 协议却只写 dense/hybrid：`scripts/run_thesis_ensemble_evaluation.py:173`、`reports/thesis-experiments/ENSEMBLE-V1/protocol.json:15-18`。
- 结论同样称只有 dense/hybrid：`reports/thesis-experiments/ENSEMBLE-V1/conclusion.md:9`。
- `ENSEMBLE-V1/conclusion.md:5-13` 和 `PUBLIC-ENSEMBLE-V1/conclusion.md:5-13` 只说“完成”及“若不胜最佳则保留”，没有明确记录实际已经发生的“不胜最佳单 seed”，不满足计划中“结论明确记录”的要求。

**影响：** 单独阅读实验协议会漏掉最佳的 lexical 方法；单独阅读 conclusion 也看不到公开 E2 0/45、解冻 3/45，以及二者均未超过最佳 seed 的核心结论。结果没有被全局隐藏，但实验级证据文字不完整且协议与执行不一致。

**修复建议：** 将协议和范围改为三种方法，并注明 lexical 是依据台账规则加入的后续修正，而非伪装成原始预登记。结论由结果生成明确数值：集成相对均值和最佳 seed 的正负方向、公开整组全对结果及风险门槛情况。修改证据文件后同步更新 manifest 哈希；无需因此重跑模型。

### P2 — “零检索时延契约”测试没有真正断言时延

**证据：** `tests/test_thesis_retrieval_comparison.py:35-45` 名称包含 zero-call latency contract，但只断言调用数和 Recall，没有断言 `retrieval_seconds_total == 0` 与 `retrieval_p95_ms is None`。

**影响：** 当前脚本和落盘结果正确，但以后回归破坏时延口径时，该测试不会失败。

**修复建议：** 将检索计时封装成可测试的小函数，分别覆盖零调用和多次调用；同时覆盖 ensemble 路径的空秒数字典分支。

### P2 — 阶段总结有措辞歧义，并声称了未直接量化的“方差降低”

**证据：**

- `reports/thesis-next-stage-summary.md:59` 的“E2 和集成的三次路由总耗时分别为 34.03 秒和 25.35 秒”实际指 **E2 集成和解冻集成**。
- `reports/thesis-next-stage-summary.md:69` 称“可以降低部分动作方差”，但结果保存的是单 seed 均值、最佳值和集成指标，没有直接的动作方差或分歧率统计。

**影响：** 成本数值本身一致，但文字主体不清；“方差降低”超出了当前直接计算的指标。

**修复建议：** 改为“E2 与解冻集成的三次路由总耗时……”；将方差表述改为“部分指标高于单种子均值”，或补充预定义的 seed 分歧率/方差指标。

## Assessment

**修复后可合并。** 未发现 P0；当前核心实现满足有效期预过滤、无 gold 排序泄漏、固定 RRF、全量压力分层、三票/概率均值、retrieve 平票及零调用时延要求。正式数值总体与 result 相符，失败目录和负结果均有保留。

合并前应修复两项实质 P1：**逐 ID 对齐防护**以及 **ENSEMBLE 协议/结论与实际执行不一致**；随后运行不涉及训练或 MPS 的对齐单元测试和只读全量 ID 审计。若该审计发现当前文件确有错配，再重跑受影响评价；否则无需重训或重跑模型实验。