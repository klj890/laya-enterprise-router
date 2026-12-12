# 本地开源候选真实推理与路由训练方案

日期：2026-09-29  
状态（2026-11-29）：已完成四轮合成 seed、公开开发集 4B/9B 配对和 12 题串行诊断。公开配对逐题最优为 81/120，低于 96/120，39 条双失败待人工复核。新合成面板有 300 条请求，Qwen 非思考模板最大输入 3,295 token，新增实测结果为 0/1,200。正式训练、校准和盲测待准入。[开发验证记录](../../reports/validation-implementation-2026-11-29.md#候选-llm-新合成开发面板)

## 1. 决策与研究边界

本阶段跳过所有付费 LLM API，但不跳过真实候选推理。研究路线调整为：

```text
公开矩阵/公开任务验证方法
          +
A100 上多个本地开源候选生成真实 outcome
          ↓
训练候选条件化路由器
          ↓
在质量约束下优化 GPU 计算成本与热态时延
```

远程 GPT、Claude、Gemini 条目保留为历史目录和未来扩展，不进入本轮训练，不产生负样本。未执行不能记录为失败。

本阶段可以回答“在指定开源配置、单 A100 和固定离线协议下，能否根据请求选择更合适的模型配置”；不能回答闭源 API 选择、真实 API 价格节省、线上多副本成本或生产企业效果。

## 2. 本地候选目录

机器可读目录：`data/candidate-router-v1/catalog-local-v1.json`。旧的混合 API 目录保留但已标记为被本方案取代，不原地伪造远程 outcome。

首轮使用四个配置，全部 BF16、无量化，避免把模型规模、量化误差和推理框架同时混入比较：

| ID | 配置 | 角色 |
|---|---|---|
| L0 | `Qwen/Qwen3.5-4B`，non-thinking | 小模型速度基线 |
| L1 | `Qwen/Qwen3.5-9B`，non-thinking | 平衡配置 |
| L2 | `Qwen/Qwen3.5-9B`，thinking | 同权重思考模式对照 |
| L3 | `google/gemma-3-12b-it`，checkpoint 默认生成配置 | 跨模型家族候选 |

Qwen3.5 官方说明默认启用 thinking，可通过 `enable_thinking=false` 关闭，并为 thinking/non-thinking 推荐不同采样参数。因此 L1/L2 是“完整配置差异”，不能把全部差异因果归于思考开关。若论文需要思考开关的因果结论，另加相同采样参数的配对控制。[Qwen3.5-9B 官方模型卡](https://huggingface.co/Qwen/Qwen3.5-9B)

Gemma 3 12B 支持 128K 上下文和多语言，但 Hugging Face 下载需要用户接受 Gemma 条款；接受前 L3 不可执行，也不可静默替换。[Gemma 3 官方模型卡](https://ai.google.dev/gemma/docs/core/model_card_3)；[Gemma 3 12B 权重页](https://huggingface.co/google/gemma-3-12b-it)

暂不纳入：

- `openai/gpt-oss-20b`：OpenAI 官方文档给出的 MXFP4 路径要求 Hopper 或更新架构，BF16 约需 48GB；当前 A100 40GB 不能作为无额外量化混杂的稳妥首轮候选。[OpenAI gpt-oss 本地运行说明](https://developers.openai.com/cookbook/articles/gpt-oss/run-transformers)
- `Qwen/Qwen3.8-27B-FP8`：权重约 30.9GB，留给 runtime、KV cache 和长输出的余量较小，须独立完成 A100 兼容性和显存 smoke 后再决定。[Qwen3.8-27B-FP8 官方权重页](https://huggingface.co/Qwen/Qwen3.8-27B-FP8/tree/main)

## 3. 数据可回答性门禁

现有请求池 3,234 条，其中 1,800 条来自原 RAG 决策数据。部分请求询问未提供的企业制度，或假定存在实时工具；它们适合训练 retrieve/skip/clarify，但不能直接评价生成答案质量。

在抽取 pilot 前，为候选请求建立不进入模型输入的 sidecar：

```json
{
  "request_id": "...",
  "answerability": "self_contained | fixture_backed | clarification_expected | unavailable",
  "required_evidence_ids": [],
  "required_tool_fixture_ids": [],
  "rubric_id": "...",
  "verifier_id": "...",
  "critical_failures": []
}
```

处理规则：

- `self_contained`：问题自身含有完成任务所需信息；
- `fixture_backed`：补充版本化的合成企业文档、结构化数据或工具结果；
- `clarification_expected`：正确行为是指出缺失信息并提出必要澄清；
- `unavailable`：缺少答案、工具或可复核标准，退出有效矩阵。

原 `retrieve/skip/clarify` 标签仅作来源信息，不能转换成“最佳模型”标签。合成 fixture 必须明确标记，不能描述为真实企业事实。

## 4. 首轮 300 请求

### 4.0 先行 60 条确定性 seed

在扩展到 300 请求前，先使用独立的 `data/candidate-router-v1/pilot-seed-v1/` 验证运行、评分和候选互补性。该 seed 为 60 条 AI 合成任务、15 个完整模板 family，train 48 / validation 12；self-contained、fixture-backed、clarification-expected 各 20 条。全部采用严格 JSON contract 和确定性 verifier。

该 seed 的 manifest 为 `data_ready=true`、`execution_ready=false`、`training_ready=false`、`outcome_count=0`。它不是人工专家数据、真实企业数据或独立测试；其目标是尽早发现“全部候选都能通过、没有路由收益”的情况，从而避免直接支付 1,200 槽位的 GPU 成本。完整记录见 `reports/pilot-seed-v1-preparation-2026-09-29.md`。

### 4.0.1 第二轮 hard seed

由于简单 seed 的 4B 已达到 57/60，先不支付更大候选成本。新增 `data/candidate-router-v1/hard-seed-v1/`：60 条 AI 合成确定性任务，train 40 / validation 20，覆盖状态计算、约束选择、规则解析、上下文聚合和必要澄清五个领域、15 个完整 family。

Qwen3.5-4B 固定 tokenizer 的离线预检为 124–1,802 token，全部低于冻结的 4,096 输入上限。下一次只先运行 4B；只有出现至少 6 个语义失败且横跨至少 2 个领域时才运行 9B。完整证据和限制见 `reports/hard-seed-v1-preparation-2026-09-29.md`。

执行后结果：4B 通过 11/60，难度审计确认参考答案和 verifier 正确后执行 9B；9B 通过 16/60。两候选有 15/60 通过/失败分歧，但 oracle 合并也只有 21/60，因此暂停进入 M0。完整结果见 `reports/hard-seed-v1-results-2026-09-29.md`。

hard seed 之后新增 `medium-seed-v1`：60 条、15 family×4、train40 / validation20，降低组合深度并要求每个 family 至少 3 个不同答案。该数据受 hard 失败结果影响，仅是开发 screen；先执行 4B，只有 25–53/60 且语义错误横跨至少2域才运行9B。准备记录见 `reports/medium-seed-v1-preparation-2026-09-29.md`。

实际 medium 4B 为11/60，41条语义错误，4条schema错误，4条无效JSON；60/60执行完成且无基础设施异常。该结果命中预冻结的 `pass<=24` 难度审计门禁，因此不运行medium 9B。下一步仅设计预冻结的bridge难度梯度，并保持独立测试不参与难度调节。结果见 `reports/medium-seed-v1-l0-results-2026-09-29.md`。

`bridge-seed-v1`在GPU运行前冻结：60条，single-step/single-condition/two-step各20条，只包含2–6条记录和最多两步操作。独立验证在冻结前发现并修复了正确项位置偏差和可绕过过滤/关联/优先级的shortcut。实际4B为49/60，按门禁授权9B；9B为55/60。oracle为57/60，但仅比最佳单候选增加2条，且4B独有成功只有2条，因此未达到原定“oracle至少+6且双方各至少3条独有成功”的路由训练门槛。后续不再自适应造合成seed，转向公开可执行任务的预冻结分层抽样。结果见`reports/bridge-seed-v1-results-2026-09-29.md`。

### 4.1 扩展目标

目标分布：

| Lane | 总数 | train | validation | 评分方式 |
|---|---:|---:|---:|---|
| 公开、自包含、可执行约束 | 180 | 144 | 36 | 官方/确定性 verifier |
| 合成企业 fixture 支撑 | 80 | 64 | 16 | 证据一致性 + 结构化 rubric |
| 澄清、信息不足和防幻觉边界 | 40 | 32 | 8 | 关键失败规则 + 盲评 |
| 合计 | 300 | 240 | 60 | — |

所有关联 conversation、family、document、repository 和来源组必须完整进入同一分区。若完整组约束无法精确达到 300，组完整性优先；采样程序应在冻结前报告实际数量和相对目标偏差，不能拆族凑数。

公开样本也必须审查可回答性：依赖未提供网页、外部知识或不可复现工具的 IFEval/FollowBench 请求不得假装可自动评分。首轮不读取 calibration-fit、calibration-cert，也不构建或读取测试集。

## 5. 真实推理矩阵

四个候选覆盖同一批请求，每格先执行一次：

```text
300 requests × 4 local configurations × 1 repeat = 1,200 outcome slots
```

每次调用必须从相同原始会话和 fixture 开始，不能把其他候选的输出接入上下文。每个 outcome 保存：

- 完整 HF commit、tokenizer/chat-template hash；
- runtime/container、CUDA、Torch、精度及有效生成参数；
- 输入 token、thinking token（能可靠解析时）、最终答案 token；
- reasoning 首 token、用户可见答案首 token、总耗时；
- model load、warmup、峰值显存、retry、finish reason；
- 原始输出、解析后最终答案、verifier 和 rubric 结果；
- timeout、OOM、截断、空输出和执行错误；
- GPU 占用时间和实际租赁账单关联信息。

未执行是缺失，不能作为失败；timeout/OOM 是实际执行结果；输出被截断可以导致质量失败，但必须保留 `finish_reason`。

## 6. A100 执行方式

使用远程服务器的一张 A100 PCIe 40GB，一次只驻留一个候选，按模型分块执行：

1. 创建与当前训练环境隔离的 inference 环境；
2. 锁定 runtime 和依赖版本；Qwen3.5 当前官方卡要求较新的 vLLM，实现前须 smoke；
3. 下载到 200GB root overlay，记录完整 revision 和文件校验和；`/mnt` 只保存紧凑证据，不保存全部权重；
4. 每个模型先用 train 子集做 5 条不计分 warmup；
5. 固定 batch、并发、request order 和 cache 策略；
6. 正式矩阵使用新的干净输出目录，smoke 输出不得混入；
7. 每个模型完成后校验槽位、状态和 hash，再释放模型并加载下一候选。

首轮输入上限为 8,192 token；超过上限返回 `unsupported`，不静默截断。标准 lane 的输出上限暂定 2,048，明确推理 lane 为 8,192；最终值在 smoke 后冻结。Qwen 使用 `--language-model-only`，本轮不启用视觉、工具或检索。

这种执行方式测量的是“候选已经驻留时”的离线 warm 性能，不包含线上按请求卸载/加载模型的时间。不能把它称作在线多模型切换时延。

## 7. 质量评估

优先级：确定性 verifier > 参考答案/fixture 检查 > 盲化人工双评。首轮不使用付费 LLM judge。

质量维度：

- 任务完成与指令遵循；
- 可验证正确性；
- fixture/证据一致性；
- 结构和格式有效性；
- 必要澄清或承认信息不足；
- 安全、隐私和关键幻觉。

关键失败一票否决，包括：编造企业制度、伪造工具执行结果、忽略必须澄清的信息缺口、结构化输出不可解析，以及给出与 fixture 冲突的关键事实。

人工评审隐藏模型名称、token 数和时延，并随机化候选顺序。先双评 50 个请求的全部输出；一致性不足时暂停，修订 rubric 后从头重评，不能挑选性保留旧评分。本地同家族模型可以做辅助诊断，但不能充当独立金标准。

## 8. 成本与时延口径

维护两本账：

1. 实付实验账单：`租赁小时 × 实际时租 + 存储等费用`，覆盖下载、空闲、加载、warmup、推理、评审、训练和失败；
2. 条件推理成本：`独占 GPU 秒 × 时租 / 3600`，用于相同硬件上的配置比较。

不知道实际时租时只报告 GPU 秒、GPU 小时、显存和吞吐，费用保持 `null`，不能填 0。批处理的整批 wall time 不能对每条请求重复累计。GPU 秒降低也不等于租期账单已下降。

分别报告：

- 冷启动模型加载时间；
- warm TTFT、最终答案 TTFT 和完成时延 P50/P95/P99；
- token/s、峰值显存、timeout/OOM；
- 每个质量通过请求的 GPU 秒；
- 固定候选与 oracle 路由的质量—计算 Pareto。

## 9. 路由训练顺序

Pilot 只有 240 个训练请求，不直接启动原计划的 40 次训练搜索：

1. B0：固定本地最高质量候选；
2. B1：固定最快候选；
3. B3：透明任务/风险/长度规则；
4. B5：全信息逐请求 oracle，仅作上界；
5. M0：结构化请求特征 + 候选元数据的轻量模型；
6. 若候选确有互补性且数据有效，再扩充 outcome 后进入 M2/M3。

质量画像只能由 train outcome 生成。validation 用于选择结构和 checkpoint；calibration-fit/cert 在最终架构和候选目录冻结后才运行候选并打开。当前没有 shadow-test，后续必须从新场景族或新来源构建，策略冻结后只读取一次。

## 10. Pilot 进入训练的门槛

全部满足才进入 M0：

- 1,200 个计划槽位都有明确状态；
- 成功执行率至少 98%，且每个失败可追溯；
- 有效 rubric/verifier 覆盖至少 90%；
- 族、会话和来源隔离审计通过；
- 至少 10% 请求出现候选质量通过/失败分歧，或存在可解释的质量—计算 Pareto 交换；
- 人工双评一致性达到预注册门槛；
- 闭源付费调用次数为 0；
- 实付与设备成本台账可以重算。

停止/暂停条件：

- 任一分区泄漏或 hash 漂移：立即停止；
- 连续 3 个同类基础设施错误：暂停诊断；
- 某配置前 30 个有效尝试中 timeout/OOM/truncation 超过 10%：暂停该配置并版本化修订；
- GPU 预算达到 80%：停止扩样并复核；达到 100%：停止；
- rubric 覆盖不足 90% 或双评一致性不足：不训练；
- 单一候选在质量和计算成本上支配其他候选，且 oracle 没有实际收益：停止扩大路由模型搜索。

## 11. 分阶段交付

| 阶段 | 输出 | 完成条件 |
|---|---|---|
| L0 数据门禁 | 60 条确定性 seed 及 300 条新开发请求 | 合成 seed 和 300 条合成面板已冻结，正式目标业务配额待审核 |
| L1 环境 smoke / seed | 四候选加载与 5 条 smoke；先行 seed 比较 | L0 Qwen3.5-4B 已完成 60 条，57/60 通过；其余未执行 |
| L1b hard seed 门禁 | 更难的 60 条开发 seed；4B/9B non-thinking | 已完成；11/60 与 16/60，暂停扩展并重设难度层 |
| L1c medium seed 门禁 | 60 条中等难度开发 screen；先4B后条件9B | 4B已完成11/60；命中难度审计门禁，未运行9B |
| L1d bridge seed 门禁 | 60条预声明梯度开发screen；先4B后条件9B | 4B 49/60、9B 55/60；oracle只增2条，停止进入路由训练 |
| L1e public screen 数据门禁 | IFEval/GSM8K/BBH 各 40 条公开开发筛选 | 120 条、验证器与来源已冻结。初版执行首条超时，保留历史证据 |
| L1f public v2 性能门禁 | 5 次合成固定长度 reference 探针 | A100/BF16 完成 5/5，预计 5,327.24 秒，超过 900 秒预算。后续批处理按版本另行验证 |
| L1g 配对公开筛选 | 120 条双候选配对及 12 条串行诊断 | 逐题最优 81/120，低于 96/120；39 条双失败待人工复核 |
| L2 目录冻结 | revision/runtime/prompt/生成参数 hash | 草案 `execution_ready=false`，候选配置和执行预算待准入 |
| L3 outcome pilot | 1,200 槽位及原始输出 | 300 条合成请求就绪，当前实测 0/1,200，完整性和失败审计待实测 |
| L4 质量评估 | verifier 与盲评结果 | 覆盖和一致性达标 |
| L5 基线训练 | B0/B1/B3/B5/M0 | validation 比较完成 |
| L6 扩样决定 | go/no-go 报告 | 明确是否进入 M2/M3 |

## 12. 允许与禁止的论文结论

允许：

- 在冻结的四个开源配置、A100 40GB 和离线请求协议下的质量—计算成本比较；
- 本地真实 outcome 上的路由器、固定候选、透明规则和 oracle 对比；
- Qwen3.5 thinking 与 non-thinking 完整配置的经验差异；
- 单机 warm 推理时延、吞吐、显存和实验租赁成本。

禁止：

- GPT、Claude、Gemini 等闭源 API 路由有效；
- 线上账单已经降低；
- 按请求动态换模的端到端时延已经验证；
- 合成 fixture 等于真实企业验收；
- validation 结果等于独立盲测或生产效果；
- L1/L2 差异完全由 thinking 开关造成。
