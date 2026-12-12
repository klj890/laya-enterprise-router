# medium-seed-v1 准备记录

日期：2026-09-29  
状态：准备阶段已完成；4B GPU 推理结果另见 `reports/medium-seed-v1-l0-results-2026-09-29.md`

## 背景与目标

hard seed 的 Qwen3.5-4B/9B non-thinking 仅通过 11/60 和 16/60，逐请求 oracle 为 21/60。它提供了失败边界，但过难，不适合作为路由训练筛选集。4B thinking 探针又在首条达到 60 秒单请求预算，没有形成有效输出。

因此新增 `medium-seed-v1`，目标是在保持确定性评分和多步能力要求的同时降低组合深度，寻找质量—时延互补区间。它是受 hard-seed 结果影响而设计的开发数据，不是独立测试。

## 数据结构

- 60 条全新 AI 合成场景；
- 5 个领域，每域 3 个 family、每 family 4 个变体；
- train 40 / validation 20；
- 同一 family 和 conversation 只进入一个分区；
- 每个 family 至少 3 个不同标准答案；
- 输出 contract 固定为 `{"answer": integer|string}`；
- 标准答案、rubric 和 verifier 不进入模型输入。

复杂度控制：

| 领域 | medium 约束 |
|---|---|
| 状态计算 | 5 个事件/一次取消；两档计费；4 节点 DAG |
| 约束选择 | 3×3 分配；5 项子集；5 条路径和单一 tie-break |
| 规则解析 | 4–5 条记录、两级优先；4 节点替代链 |
| 上下文聚合 | 10–12 条记录；两表 join；10 个有序事件 |
| 必要澄清 | 2–3 个必填条件；4 个实体；单位来源优先级 |

展示顺序与获胜 ID 分别变化，降低通过列表位置猜答案的风险。medium/hard 使用同一 family 分区归属，因此后续合并 outcome 时不会把同一能力 family 拆到 train/validation 两侧。

## 当前门禁

manifest 当前保持：`data_ready=true`、`execution_ready=false`、`training_ready=false`、`outcome_count=0`。

4B 执行后的决策顺序冻结为：

1. 运行不完整或数据/解析审计失败：停止；
2. 严格通过不超过 24/60：先审计难度，不扩模；
3. 严格通过至少 54/60 且语义错误不超过 3：判定天花板，停止扩模；
4. 通过 25–53/60，且至少 6 个语义错误横跨至少 2 个领域：运行一次 9B non-thinking；
5. 其他情况：暂停并人工复核协议。

即使 4B/9B 存在分歧，也只有同时满足以下条件才允许扩展 300 请求开发矩阵：oracle 至少 48/60；oracle 比最佳单候选至少多 6 条；每个候选至少 3 条独有成功；互补成功横跨至少 2 个领域。60 条 screen 本身不用于训练路由器。

## 独立验证与执行器

独立验证者从模型可见 prompt 提取事实并使用替代算法重算，60/60 标准答案一致；60 个 prompt 唯一，与 pilot/hard 无精确 prompt 重复，family/conversation 无跨分区，未发现完整 expected 对象泄漏。11 项攻击式审计正确拒绝内容篡改、跨分区、会话复用、schema 类型混淆、symlink、extra/missing 文件、duplicate key 和 NaN。

专用 4B runner 和冻结计划已准备：

- `scripts/run_medium_candidate_seed.py`
- `data/candidate-router-v1/run-plans/medium-seed-v1-l0-qwen35-4b-v1.json`

执行前会验证 medium manifest、固定 model revision、BF16、non-thinking、采样参数和预算，并要求 snapshot 目录名等于冻结 revision，记录 config/tokenizer/chat-template/index 小文件 SHA256。它不重新哈希约19GB以内的全部权重分片，因此模型身份仍依赖本地 Hugging Face snapshot 完整性。

独立检查发现并复现 run 级显存峰值曾错误取最后一个请求峰值；现已改为聚合模型加载及所有请求最大值，并用60条CPU mock覆盖“早期请求峰值更高”和“加载峰值更高”两种情况。medium focused 5/5、runner focused 5/5、完整仓库 unittest 138/138，编译、冻结审计和 `git diff --check` 均通过。

## tokenizer 预检

使用本地固定 Qwen3.5-4B tokenizer、`enable_thinking=false`、offline 模式：

| 指标 | 数值 |
|---|---:|
| 请求数 | 60 |
| 最小 token | 91 |
| 平均 token | 163.93 |
| 中位数 token | 152 |
| 最大 token | 290 |
| 超过 4,096 | 0 |

预检没有使用 GPU 或付费 API。

## 结论边界

- medium seed 是由既有失败结果驱动的开发数据，validation 不能称为盲测；
- 合成、确定性任务不能替代真实客户流量和领域专家验收；
- 本文冻结并记录的是执行前准备状态；后续 4B outcome 不回写本输入 manifest；
- 4B 后续严格通过 11/60，命中“先审计难度”门禁，未运行 9B；
- 该结果仍不能推断 4B/9B 候选互补性或路由收益；
- 实际时租未知时费用保持 `null`。
