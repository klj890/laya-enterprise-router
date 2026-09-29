# LLM/API 决策路由模型调研与当前项目评审

日期：2026-09-29
范围：面向“根据客户问题与上下文选择 LLM、推理预算和必要升级路径”的开源研究/工程方案、闭源托管产品，以及本仓库的可复用能力与差距。
证据等级：优先论文、官方代码和官方产品文档。厂商内部结果不作为独立复现实验；不同数据、模型池、价格和质量定义下的节省比例不可直接横向排名。

## 1. 执行摘要

1. 当前成熟路线不是单一“难度分类器”，而是四类方法并存：请求前的强弱模型分类、请求后的自验证级联、逐候选质量/成本预测、以及模型与测试时计算联合分配。
2. 开源研究中最值得本项目直接参考的是：RouteLLM 的成对偏好与阈值基线、AutoMix 的验证后升级、BEST-Route 的模型与测试时计算联合选择、LLMRouterBench 的完整候选结果矩阵、vLLM Semantic Router 的生产分层架构。
3. 闭源产品普遍提供单入口和 cost/balanced/quality 模式，但训练细节与领域外性能不透明。AWS 公布了相对完整的内部评估；Azure、Google、OpenRouter主要公开能力和配置，仍要求用户在自己的 workload 上评估。
4. 本项目在数据隔离、校准、abstain、checkpoint 审计和本地低时延方面有良好基础；但它目前是固定三类的 RAG 信息需求分类器，不是生成模型路由器。
5. 最高优先级不是立刻改三分类 head，而是新增候选目录、逐请求×逐配置结果矩阵、质量/费用/时延标签、独立的第二级选择器，以及 OpenAI-compatible 执行与遥测层。
6. 推荐首轮只比较两个模型与两个实际可控 effort，最多四个动作；先证明模型互补性和路由价值，再增加模型数量或共享编码器复杂度。

## 2. 分类框架

本报告把容易混淆的三种“路由”分开：

| 层级 | 决策对象 | 典型系统 | 与本项目关系 |
|---|---|---|---|
| AI Gateway / deployment routing | 供应商、区域、健康实例、限流、失败转移 | LiteLLM、Envoy AI Gateway | 需要，但不等于语义模型选择 |
| Semantic/model routing | 哪个模型、哪种推理配置、是否级联 | RouteLLM、AWS Bedrock Router、Azure Model Router | 新研究的第二级核心 |
| Information/action routing | 是否澄清、检索、工具或直接处理 | 当前 Laya router | 当前项目已经覆盖的第一级 |

一个生产系统可能同时经过三层。vLLM Semantic Router也明确将 AI gateway、语义模型选择和模型池内实例调度分开；这一分层比把所有逻辑放进一个分类标签更适合本项目。

## 3. 开源研究与工程方案

### 3.1 RouteLLM

**定位。** 在强模型和弱模型之间按请求动态路由，主要使用人类偏好/竞技场对战数据训练“强模型胜出概率”。官方实现包含相似度加权、矩阵分解、BERT/因果 LLM 分类器，并通过阈值控制调用强模型比例。

**架构。**

```text
prompt
  → router(prompt, strong_model, weak_model)
  → strong-win score ∈ [0,1]
  → threshold
  → strong 或 weak
```

矩阵分解版本显式学习 prompt 与 model 的潜在表示；运行时接口仍以成对模型和阈值为主。官方代码提供 OpenAI-compatible server 和离线评估框架。

**公开结果。** 论文报告部分场景在不损失质量的情况下成本降低超过 2 倍；官方仓库进一步报告在 MT-Bench 等基准上维持 95% GPT-4 表现时最高节省约 85%。这些数字依赖旧模型对、基准与相对质量定义，不能直接外推到企业中文或当前价格。

**优点。** 训练目标清晰、实现轻量、阈值可形成完整质量—成本曲线、适合作为必须击败的 learned baseline。

**局限。** 主要是二选一；训练信号偏向人类偏好而不一定等于任务正确性；没有原生建模 reasoning effort、硬 SLA、企业证据充分性和后生成校验。

**对本项目的价值。** 作为 `strong × weak` 的 P0 基线最合适；可以复用其阈值扫描与成对偏好思想，但不能用当前 `retrieve/skip/clarify` 标签代替强弱模型胜负。

来源：[论文](https://arxiv.org/abs/2406.18665)、[官方代码](https://github.com/lm-sys/RouteLLM)。

### 3.2 RoRF

**定位。** 对 prompt embedding 训练随机森林，预测两个候选模型的相对选择；提供基于 Jina 或闭源 embedding 的预训练 pairwise router。

**架构。**

```text
prompt → embedding → random forest → model A/B score → calibrated threshold
```

训练数据要求同时包含输入和两个候选模型的实测 score；默认约 100 棵树、最大深度20，并提供阈值校准工具。

**优点。** 非常适合小数据、低成本、可解释特征重要性和快速 CPU 推理；是比深度网络更有价值的简单基线。

**局限。** Pairwise、模型池变化需要重新构造训练问题；embedding质量限制明显；没有动态成本、时延分位数或多目标硬约束。

**对本项目的价值。** 在训练新的 Laya 多目标 head 前，先做 embedding + random forest，能判断复杂深度模型是否真的必要。

来源：[官方代码与模型说明](https://github.com/Not-Diamond/RoRF)。

### 3.3 AutoMix

**定位。** 先让较小模型回答，再用 few-shot self-verification 估计答案可靠性；由于自验证有噪声，使用 POMDP 决定接受还是升级到更大模型。

**架构。**

```text
small model answer
  → self-verification / confidence
  → POMDP policy
  → accept 或升级到 larger model
```

**公开结果。** 在5个模型、5个挑战数据集上，论文报告在可比表现下计算成本降低超过50%。

**优点。** 使用了生成后的信息，通常比只看 prompt 更容易发现弱模型失败；天然适合有限级联。

**局限。** 必须先支付小模型生成和验证成本；自评可能过度自信；延迟是串行累加；开放式企业答案缺乏可靠 verifier 时风险较高。

**对本项目的价值。** 适合设计“首次生成 → 确定性/学习型检查 → 最多一次升级”，但应把总费用和尾时延完整计入，不能只报首次调用节省。

来源：[论文](https://arxiv.org/abs/2310.12963)。

### 3.4 FrugalGPT

**定位。** 将 prompt adaptation、LLM approximation 和 LLM cascade 统一为预算约束下的成本优化，学习多个 API 的调用顺序和停止条件。

**架构。** 小/便宜模型先回答，评分器判断质量，不满足门槛再调用更强模型；策略根据预算选择级联。

**公开结果。** 论文在其实验设置中报告：可达到最佳单模型表现并最高降低约98%成本，或在相同成本下比 GPT-4 高约4%准确率。该数字来自当时模型价格和特定任务，不是通用节省承诺。

**优点。** 明确将级联全部调用纳入成本，适合建立固定模型、固定级联和 learned cascade 基线。

**局限。** 级联尾时延高；早期答案质量评分决定整个系统上限；模型和价格发生漂移时需要重估。

**对本项目的价值。** 参考其预算约束和级联成本核算，不建议第一版就把复杂级联作为唯一方案。

来源：[论文](https://arxiv.org/abs/2305.05176)。

### 3.5 BEST-Route

**定位。** 联合选择模型和同一模型的采样次数 `n`，让便宜模型通过 best-of-n 获得额外测试时计算，而不是默认升级到昂贵模型。

**架构。** 对每个请求估计不同 `(model, n)` 的成功/奖励分布，在质量阈值下选择成本最低配置；训练数据需要每个模型的多次响应和代理奖励。

**公开结果。** ICML 2025论文报告最高降低60%成本、性能下降少于1%。官方数据准备示例对每个 prompt、每个模型采样20个回答，说明其反事实矩阵成本并不小。

**优点。** 证明“选择模型”和“分配测试时计算”应联合考虑；与本项目的 model × effort 目标高度相关。

**局限。** best-of-n 不是所有闭源 API 的 reasoning effort；需要可靠 reward model/选优器；多采样放大延迟、token与评估成本。

**对本项目的价值。** 论文创新定位和实验设计必须将其作为关键对照；我们的差异应放在企业信息获取前置、硬约束、推理档位合法性和漂移适应，而不是声称首次联合路由计算预算。

来源：[论文](https://arxiv.org/abs/2506.22716)、[官方代码](https://github.com/microsoft/best-route-llm)。

### 3.6 R2-Router

**定位。** 联合选择模型与输出长度预算，显式挑战“每个模型在每个请求上只有固定质量和成本”的假设。

**架构。** 为每个 `(model, length budget)` 预测可达质量与成本，并用长度约束指令执行选定配置。

**公开结果。** 2026年预印本报告相对现有路由方法达到相近/更好表现并降低约4--5倍成本。它仍是新预印本，实验和复现成熟度需单独核查。

**优点。** 与 `model × effort/output budget` 最接近；强调同一模型的配置也是动作空间。

**局限。** 输出长度与隐藏推理计算并不等价；长度约束可能直接损害答案完整性；公开结论尚需要更多独立复现。

**对本项目的价值。** 数据 schema 必须把 `model version / reasoning effort / output limit` 全部作为候选属性，不能只记模型名。

来源：[论文](https://arxiv.org/abs/2602.02823)。

### 3.7 RouterBench 与 LLMRouterBench

**定位。** 它们不是单一路由模型，而是候选模型结果矩阵、成本数据、路由基线和统一评估框架。

RouterBench公开超过405K条模型推理结果。LLMRouterBench进一步覆盖33个模型、21+数据集、400K+实例、10类代表性路由算法，并以 Collector → Evaluator → Adaptor 分层。

**关键发现。** LLMRouterBench报告：多个复杂路由方法在统一条件下差距有限，部分近期或商业路由器不能稳定击败简单基线；扩大模型池存在边际收益递减，模型召回错误仍造成明显 oracle gap。

**对本项目的价值。** 这是最重要的方法论参考：先采集同请求跨候选的完整结果矩阵，保留 raw output、ground truth、score、prompt/completion tokens与cost，再训练 selector。没有这一层，无法验证模型互补性、oracle上界或路由 regret。

来源：[RouterBench论文](https://arxiv.org/abs/2403.12031)、[LLMRouterBench论文](https://arxiv.org/abs/2601.07206)、[LLMRouterBench代码](https://github.com/ynulihao/LLMRouterBench)。

### 3.8 vLLM Semantic Router

**定位。** 生产级、可编程的 Mixture-of-Models 决策层，不加载生成模型权重；位于 gateway 与后端模型池之间。

**架构。**

```text
Envoy / API Gateway
  → signals（请求、身份、会话、内容）
  → projections（分数、分区、band）
  → decisions（硬约束与候选集合）
  → algorithm（static / RouterDC / AutoMix / KNN / KMeans / SVM / MLP 等）
  → route plugins / bounded multi-model path
  → provider model pool
  → telemetry / replay / evaluation
```

训练端要求先对每个候选模型跑 benchmark，记录质量和时延，再训练 KNN/KMeans/SVM/MLP artifact；文档明确警告不能从模型名自动得到可信标签。

**优点。** 控制面/数据面分离；candidate set与选择算法分离；显式处理身份、隐私、能力、会话稳定性、插件、遥测、回放和部署；最适合作为工程架构参考。

**局限。** 功能面较大、配置复杂；learned selector仍标记为实验性；它不是生成 agent 本身，也不能替代用户自己的质量数据和后端调度。

**对本项目的价值。** 不建议复制整个系统，但应直接借鉴 `catalog → signals → constraints → candidate set → scorer → policy → telemetry` 的模块边界，并明确我们的本地决策模型与未来 gateway/模型服务各自职责。

来源：[系统架构](https://github.com/vllm-project/semantic-router/blob/main/website/docs/overview/semantic-router-overview.md)、[训练流水线](https://github.com/vllm-project/semantic-router/blob/main/src/training/model_selection/ml_model_selection/README.md)。

### 3.9 LiteLLM Auto Routing

**定位。** 开源 gateway 侧的自动路由与部署调度。新 Auto Routing支持启发式、关键词、语义规则、小型 LLM classifier、自定义插件和 Thompson sampling pool；另有最低成本、最低时延、least-busy、用量感知与session affinity。

**优点。** OpenAI-compatible、供应商适配、成本与时延观测、限流/回退/重试成熟；适合执行层和对照规则。

**局限。** Gateway的最低成本/最低时延部署选择不等于答案质量路由；语义配置需要人工规则或自备分类器；Beta接口可能变化。

**对本项目的价值。** 可将它作为未来执行/遥测层，而不是替代本地质量预测模型；尤其值得借鉴 session affinity、缓存命中、端到端TTFT与处理开销的单独观测。

来源：[Auto Routing](https://github.com/BerriAI/litellm-docs/blob/main/docs/proxy/auto_routing.md)、[路由与session affinity](https://github.com/BerriAI/litellm-docs/blob/main/docs/routing.md)。

## 4. 闭源/托管决策路由产品

### 4.1 Amazon Bedrock Intelligent Prompt Routing

**架构公开度。** 闭源质量预测器。分析 prompt，预测两个候选模型的响应质量，以 `responseQualityDifference` 控制何时使用非fallback模型；当前配置要求恰好两个同一模型家族的模型。

**能力。** 默认或自定义 router；返回实际所选模型；在质量差未达门槛时使用 fallback。

**官方性能数据。** AWS在内部/公开混合集上报告：

| 模型家族 | ARQGC | 在匹配强模型质量条件下成本节省 | TTFT收益 |
|---|---:|---:|---:|
| Nova | 0.75 | 35% | 9.98% |
| Anthropic | 0.86 | 56% | 6.15% |
| Meta | 0.78 | 16% | 9.38% |

另一个数百prompt内部测试报告 Anthropic 路由节省60%并匹配Claude 3.5 Sonnet v2质量；RAG数据平均报告63.6%节省、87%请求路由到Haiku。路由附加组件P90开销约85ms。

**必须附带的限制。** 上述是AWS内部定义和旧模型池结果，不是独立复现；ARQGC只适合在同一family内比较。官方文档还明确：只优化英文，不能按应用自身表现数据自适应，专业/领域任务未必最优。

**值得借鉴。** 两模型起步、显式质量差门槛、固定fallback、报告router overhead、按family限制动作空间。

来源：[产品文档](https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-routing.html)、[GA与基准说明](https://aws.amazon.com/blogs/machine-learning/use-amazon-bedrock-intelligent-prompt-routing-for-cost-and-latency-benefits/)。

### 4.2 Microsoft Foundry Model Router

**架构公开度。** 官方称其为训练后的语言模型，读取完整请求，包括system/user消息、tool定义和会话历史，判断任务类型、复杂度和推理需求，再从允许的模型子集中选择。

**策略。** `Balanced / Cost / Quality` 三模式。官方概念文档举例：Balanced在距该prompt最高预测质量约1--2%的候选中选最低成本；Cost允许约5--6%质量带；Quality忽略成本选预测质量最高者。候选子集、区域和部署策略先形成硬约束。

**公开性能数据。** 官方文档没有给出可独立复现的大规模统一数字。一个Microsoft社区示例只有10个prompt，报告约4.5%--14.2%节省，样本过小，不应作为性能结论。

**局限。** 核心训练数据、模型和置信度不透明；每轮可能重新选模型，可能影响会话一致性和provider cache；最小候选上下文窗口可能限制整个router，需配置subset。

**值得借鉴。** 完整会话+tools输入、可观察实际选择、model subset、质量带与三种用户偏好模式，以及“托管路由仍必须按自己的workload评估”的产品原则。

来源：[工作原理](https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/model-router-how-it-works)、[概念与质量带](https://learn.microsoft.com/azure/foundry/openai/concepts/model-router)、[评估指南](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/evaluate-model-router)。

### 4.3 Google Vertex AI Model Optimizer

**架构公开度。** 闭源单一meta-endpoint。用户选择 `cost / balanced / quality`，服务在Gemini Flash、Pro或其他可用版本间选择“适合任务的智能等级”。

**计费。** 动态价格取决于实际使用的智能等级；官方定价页只给出不同输入输出比例下的价格区间示例，并明确这些区间不是保证。服务仍标记为Experimental，且可能使用实验模型版本。

**公开性能数据。** 未找到官方可复现的router质量/节省benchmark；价格区间不等于节省效果。

**值得借鉴。** 将用户偏好作为策略输入而不是训练标签；价格由实际路线结算；模型版本和实验状态必须写入执行记录。

来源：[官方定价与产品说明](https://cloud.google.com/vertex-ai/generative-ai/pricing)。

### 4.4 OpenRouter Auto Router / NotDiamond

**架构公开度。** OpenRouter Auto Router由NotDiamond提供决策能力，公开说明会考虑prompt复杂度、任务类型和模型能力；支持限制allowed models、session stickiness和cost/quality tradeoff。核心服务模型闭源。

**能力。** 跨供应商候选池；响应返回实际模型；候选池会随产品更新。与provider routing和错误fallback是不同概念。

**公开性能数据。** 当前官方Auto Router文档没有提供足以独立比较的固定benchmark。NotDiamond SDK和自定义训练接口公开，但服务训练细节和泛化数据不透明。

**值得借鉴。** 逻辑route ID与物理模型解耦、allowed-model硬约束、session stickiness，以及在响应中回传实际模型。

来源：[OpenRouter Auto Router](https://openrouter.ai/docs/guides/routing/routers/auto-router)、[NotDiamond自定义router](https://docs.notdiamond.ai/docs/router-training-quickstart)。

### 4.5 OpenAI GPT Auto Router（产品侧参考）

**架构公开度。** GPT-5系统卡描述了fast model、deeper reasoning model和实时router组成的统一系统。路由信号包括对话类型、复杂度、工具需求和显式意图；持续训练信号包括用户切换模型、回答偏好和可测正确性。

**性能。** 没有公开可拆分的router独立质量、成本或延迟benchmark；它是ChatGPT产品系统的组成部分，不等同于一个可由本项目直接调用或复现的通用API router。

**值得借鉴。** 把显式用户意图、工具需求和真实行为反馈纳入长期学习；但在本项目获得带propensity的授权反馈前，不应直接做在线学习。

来源：[GPT-5系统卡](https://cdn.openai.com/gpt-5-system-card.pdf)。

### 4.6 Anthropic adaptive thinking（非跨模型router）

Anthropic公开的是模型内部的adaptive thinking：由query complexity和effort共同决定是否/多久思考。它不是公开的跨Haiku/Sonnet/Opus通用自动路由器，因此不应和AWS/Azure的model router混为一类。

**值得借鉴。** `effort`只是控制信号，不是精确reasoning token标签；不同模型允许的effort/预算不同；候选合法性mask必须成为catalog的一部分。

来源：[adaptive thinking文档](https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering/prompt-templates-and-variables)。

## 5. 性能数字的可比性

| 方案 | 官方/论文公开数字 | 证据性质 | 不能直接推出 |
|---|---|---|---|
| RouteLLM | 部分场景成本降低>2×；仓库称维持95% GPT-4表现最高省85% | 公开论文/旧基准 | 当前企业中文、当前模型价格表现 |
| AutoMix | 可比性能下成本降低>50% | 公开论文，5模型×5数据集 | 开放式企业答案和低尾时延 |
| FrugalGPT | 最高省98%，或同成本准确率+4% | 公开论文、当时API/任务 | 所有流量的现实生产节省 |
| BEST-Route | 最高省60%，性能下降<1% | ICML 2025论文 | reasoning effort等同best-of-n |
| R2-Router | 报告4--5×更低成本 | 2026预印本 | 已有充分独立复现 |
| AWS Bedrock | family节省16%--56%，TTFT收益约6%--10%；特定RAG平均63.6% | 厂商内部+公开集 | 跨family排名或应用专属表现 |
| Azure Model Router | 官方社区10 prompt示例省4.5%--14.2% | 极小厂商示例 | 稳定总体性能 |
| Google Model Optimizer | 动态价格范围 | 产品定价示例 | 质量非劣或实际节省 |
| OpenRouter Auto | 无固定公开基准 | 产品能力说明 | 相对自建router性能 |

本项目后续必须统一使用同一请求集合、同一候选版本、同一冻结价格、同一质量rubric和配对统计，才能公平比较。

## 6. 当前项目架构复核

### 6.1 当前数据流

```text
完整state + 固定rag_action schema
  → Laya编码、三个option marker、左截断与动态padding
  → encoder
  → type_emb + Transformer decision head
  ├─ E1/E3 scorer → retrieve/skip/clarify logits
  └─ E2共享trunk → clear/knowledge二元readout → 三类联合概率
  → 温度校准
  → 动作置信阈值，否则abstain
  → /route 开发API
```

### 6.2 已有优势

1. **任务边界清晰。** README明确该模型判断信息来源，不生成答案，也不选择生成模型。
2. **训练/测试隔离意识强。** 训练候选只读train/validation，按family、conversation和request检查隔离；calibration与策略选择另行处理。
3. **安全拒绝路径。** v3策略为每个动作设阈值，低置信输出`abstain`，不会静默伪装为某个确定动作。
4. **可审计训练。** E3核查了目标层变化、冻结tensor不变、最佳快照恢复和重载NLL一致。
5. **本地性能基础。** 旧v2常驻短请求P95约38.69ms；E3在MPS/FP32上可运行，适合做低成本前置决策器。
6. **共享表示已有原型。** E2的factorized模型已实现一次encoder、共享trunk和两个readout，可用于研究多任务共享，但其语义仍是task clear/knowledge need。
7. **长请求契约意识。** 已有原文跨度、依赖、token/任务预算和unsupported边界，尽管尚未成为完整语义路由路径。

### 6.3 结构性缺口

| 缺口 | 当前事实 | 对模型路由的影响 |
|---|---|---|
| 监督目标不匹配 | 只有RAG三类/因子标签 | 无法学习候选模型质量或最优effort |
| 固定选项 | schema与option顺序固定为三动作 | 无动态candidate set、route embedding、合法性mask |
| 无结果矩阵 | 没有同请求×候选的回答、质量、usage、费用和时延 | 无oracle、regret、反事实或经济结论 |
| 无候选catalog | 无版本、能力、价格、区域、上下文和数据策略 | 不能先做硬过滤或应对漂移 |
| API未统一 | serve只加载原Laya Agent；E2专用loader和long_task未接入 | 研究候选无法进入统一运行时 |
| 无生成后验证 | 只有请求前置信策略 | 不能实现AutoMix式受控升级 |
| 长输入尚未闭环 | 默认max_len=256左截断；结构long path未接serve | 长会话/工具定义可能丢失关键路由信号 |
| 观测不足 | API不记录实际生成模型、effort、billed usage、TTFT、升级成本 | 无法校准或监控经济效果 |
| 旧评估器不兼容新动作 | `classification_metrics`会对`abstain/unsupported`执行三类索引 | 新策略失败请求可能直接报错，不能沿用为验收器 |
| 当前候选未验收 | E3仍是合成validation candidate、不可部署 | 不能把现有79.58%当生产前置模块证明 |

关键实现证据：

- 固定schema与Laya加载：`src/enterprise_router/runtime.py`
- E1/E3训练与候选隔离：`src/enterprise_router/train.py`
- E2共享trunk/双头：`src/enterprise_router/factorized.py`
- v3阈值与abstain：`src/enterprise_router/policy_v3.py`
- 当前HTTP接口：`src/enterprise_router/serve.py`
- 未接入的结构长路径：`src/enterprise_router/long_task.py`

## 7. 最值得参考的设计

### 7.1 直接采用为基线

1. **RouteLLM matrix factorization / threshold curve：** 两模型首轮 learned baseline。
2. **RoRF：** embedding + random forest，验证深度模型是否必要。
3. **固定强模型、固定弱模型、透明规则：** 防止复杂router只是在增加噪声。
4. **完整oracle：** 仅作为离线上界，不能作为可部署策略。

### 7.2 借鉴数据与评估

1. **LLMRouterBench Collector → Evaluator → Adaptor：** 将API采集、任务评分和算法输入解耦。
2. **同请求配对矩阵：** 所有候选结果同分区，支持配对差值、regret和Pareto分析。
3. **统一记录raw output、质量、token、实际费用和时延：** 不用静态单价×固定token比代替真实执行。
4. **简单基线优先：** 模型池互补性不足时停止训练复杂router。

### 7.3 借鉴生产架构

1. **vLLM Semantic Router：** `signals → constraints → candidate set → algorithm → plugins → telemetry`。
2. **Azure/Google：** `cost / balanced / quality`是策略档位，不是训练类别。
3. **AWS：** 两模型、质量差阈值、固定fallback和单独router overhead。
4. **OpenRouter/LiteLLM：** logical route与physical model分离、session affinity、响应回传实际模型。
5. **AutoMix：** 确定性检查优先、最多一次升级，并报告级联总成本/时延。
6. **BEST-Route/R2-Router：** 将model、effort/output limit都编码为候选配置，不把计算预算当全局常数。

## 8. 推荐改造路线

### P0：先建立可验证问题（必须完成）

1. 保持当前RAG路由器独立，不覆盖`checkpoints/e3-v3-seed73`。
2. 冻结两个模型×两个合法effort、价格、能力、区域、SLA和fallback；创建版本化candidate catalog。
3. 新增`router-v2`数据契约：request/context版本、候选配置、raw answer、质量分项、billed usage、TTFT、总时延、错误与重试。
4. 先做200--400请求的小型完整结果矩阵；同一会话/场景及所有候选结果同分区。
5. 建立确定性verifier优先、盲化评审为辅的质量rubric；关键企业任务人工复核。
6. 新建Outcome评估器：把`abstain/unsupported/error/timeout`保留为结果，不丢请求；支持同请求配对差、聚类区间、regret和全请求总成本。
7. 明确区分单条`predicted_success_probability`与在独立样本上认证的策略/分组风险界。支持不足时输出`unknown`，不能把单条分数称为质量保证。
8. 新建独立执行账本和总预算：所有provider重试、语义升级和fallback共用attempt、费用与deadline上限；fallback也必须重新通过能力、区域、隐私和剩余预算约束。
9. 实现固定强/弱、规则、RoRF、RouteLLM式pairwise四类基线。
10. 只有当候选互补性、oracle gap和可实现节省足够时才进入神经router训练。

### P1：独立第二级结果预测器

1. 新建candidate encoder，不复用固定三个option marker假装兼容。
2. 使用`request representation + route embedding`逐配置输出：`P(success)`、质量维度、输入/缓存/输出/reasoning usage分布、TTFT/总时延分位数和失败类型。金额由版本化计费函数计算；直接拟合美元金额会破坏“价格变化只重算策略”的性质。
3. 策略层先做能力/隐私/上下文/SLA硬过滤，再按质量下界选择最低总成本。
4. 在独立calibration上校准概率与质量下界；测试只做一次冻结验收。
5. 新建版本化checkpoint和API响应，保留预测、最终选择、实际执行与fallback原因。
6. 新模型不能仅靠未验证的route embedding直接启用；采用`registered → capability-verified → sampled → calibrated → enabled`生命周期。

### P2：级联、共享和在线适应

1. 增加生成后verifier与最多一次升级，对照AutoMix/FrugalGPT。
2. 比较独立encoder、共享冻结encoder和共享微调encoder；同时检查RAG旧任务是否退化。
3. 接入OpenAI-compatible gateway和真实遥测，但先影子运行，不改变客户实际路线。
4. 只有存在授权探索概率和回滚门槛时，才研究contextual bandit、IPS或doubly robust评估。
5. 增加模型版本/价格漂移、候选缺失、跨域和新模型冷启动测试。

## 9. 推荐首轮实验表

| 实验 | 方法 | 目的 |
|---|---|---|
| B0 | 固定最强配置 | 质量上界与成本基准 |
| B1 | 固定最便宜配置 | 费用下界与质量风险 |
| B2 | 透明规则 | 工程可解释基线 |
| B3 | RoRF | 小数据非线性基线 |
| B4 | RouteLLM式pairwise/MF | 偏好式learned baseline |
| R1 | 逐配置多目标结果预测器 | 推荐主模型 |
| C1 | R1 + 一次verifier升级 | 级联收益/尾时延代价 |
| A1 | R1共享当前Laya encoder | 共享表征消融，不先作为默认方案 |

主验收不能是route accuracy，应使用：质量非劣、每个质量通过请求的总成本、P95/P99总时延、SLA违约、关键失败、升级率、abstain率、相对oracle regret和置信区间。

## 10. 对论文选题的影响

仅“自动选择强弱模型”不新；仅“选择模型+思考长度”也已有BEST-Route和R2-Router近邻。更有辨识度的论文主线是：

> 企业信息充分性约束下，面向模型与推理预算的两阶段可校准资源路由

可验证贡献应是：

1. 分离“缺企业信息”和“缺推理能力”；
2. 检索/工具前后证据状态驱动的二阶段选择；
3. 动态candidate catalog与配置条件结果预测；
4. 质量下界、安全、隐私与SLA硬约束；
5. 完整反事实矩阵、校准拒答和级联误差分析；
6. 合成开发集、盲测与真实去标识影子流量之间的外部有效性。

## 11. 最终判断

当前项目不应直接“换标签继续微调”。最值得保留的是它的轻量本地encoder、严格分区、校准/abstain、审计和第一级信息路由；最需要新建的是第二级结果数据与策略执行系统。

技术路线建议采用“研究算法自建、网关能力复用”：

- 自建：候选结果矩阵、质量评估、逐配置预测器、校准和受约束策略；
- 参考/复用：vLLM Semantic Router的模块边界、LiteLLM/OpenAI-compatible执行与遥测、RouteLLM/RoRF基线；
- 外部对照：AWS/Azure/Google/OpenRouter托管router，仅在获得授权预算后用同一冻结测试集比较。

这样既保留论文的算法与实验贡献，也避免重新实现供应商适配、重试、限流、session affinity和基础可观测性。
