# 决策模型研究调研：相关论文与 Hugging Face 开源模型

> 调研日期：2026-11-28  
> 对应课题：基于 `convaiinnovations/laya` 多语言底座的企业知识库路由决策头研究（`retrieve` / `skip` / `clarify` 三分类与置信度校准）

## 1. 相关学术论文（Google 学术 / 预印本）

本课题横跨**非自回归校准决策模型**、**自适应检索路由（Adaptive RAG）**与**对话澄清策略（Clarify vs. Answer）**三个细分方向，以下是核心相关文献：

| 方向 | 论文与年份 | 核心机制 | 与当前课题的关联度与借鉴点 |
| :--- | :--- | :--- | :--- |
| **非自回归决策模型** | [From Laya to Vega: Open Non-Autoregressive Decision Models with Calibrated Probabilities](https://www.preprints.org/manuscript/202611.0781) (M & M, 2026) | 提出 RLCD（基于严格适当评分规则的强化学习）、多轮前缀切片 TD(λ=1.0) 与温度缩放校准 | **直接底座论文**：阐述了为何纯交叉熵或准确率奖励会破坏校准、为何 `act_head` 信号较弱而应采用置信度阈值与 `abstain` 机制 |
| **自适应检索决策** | [Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity](https://arxiv.org/abs/2403.14403) (Jeong et al., [NAACL 2024](https://aclanthology.org/2024.naacl-long.389/)) | 用小型 LM 分类器预测问题复杂度，在“无检索 / 单步 RAG / 迭代 RAG”间动态路由 | 经典的 **retrieve vs. skip** 路由范式，可作为实验中的强基线或复杂度标签构造参考 |
| **自适应检索决策** | [Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](https://arxiv.org/abs/2310.11511) (Asai et al., ICLR 2024) | 通过特殊反思 token 在生成过程中自主决定是否触发检索并评估证据相关性 | 属于“生成模型内生决策”，与“独立前置 System-1 路由头”形成架构对照 |
| **Agentic RAG 路由** | [RouteDRAG: Learning to Route and Control Agentic Execution for Multimodal Document RAG](https://arxiv.org/abs/2610.36444) (2026，预印本) | 在多模态文档 RAG 上预测 Agent 相对短路径的收益，并通过动态工作区控制工具使用与终止 | 路径与执行控制的参考，评测对象为多模态文档 |
| **成本感知 RAG 路由** | [Cost-Aware Query Routing in RAG (CA-RAG)](https://arxiv.org/html/2606.02581v1) (2026) | 按查询在“免检索直接推理”到“Top-k 稠密检索”策略包间路由，显式优化质量与延迟/Token 成本 | 为 `skip`（省延迟）与 `retrieve`（保召回）阈值策略提供效用函数建模思路 |
| **澄清与回答决策** | [Clarify, Abstain or Answer? Strategising in Conversation with Belief-Augmented Generation](https://arxiv.org/abs/2605.25831v2) (2026) | 从多个采样回答构成信念状态，辅助模型在多轮歧义问答中选择澄清、拒答或作答。论文报告区分澄清和拒答仍有困难 | 对照本项目如何分别计量缺少用户输入、缺少企业规则及执行弃权 |
| **查询消歧与改写** | [RQ-RAG: Learning to Refine Queries for Retrieval Augmented Generation](https://arxiv.org/abs/2404.00610) (2024) | 为检索增强问答学习显式查询改写、拆解和消歧 | 查询处理的参考。用户澄清动作以 Qulac 等对话检索工作为独立参照 |
| **偏好对齐路由** | [Arch-Router: Aligning LLM Routing with Human Preferences](https://huggingface.co/papers/2506.16655) (2025) / [RouteLLM: Learning to Route LLMs with Preference Data](https://arxiv.org/abs/2406.18665) (ICLR 2025) | 用紧凑路由器将查询映射到领域-动作偏好或强弱模型对，平衡效果与推理成本 | 后续若将路由从“是否查库”扩展到“路由到不同模型/工具”时可直接参考 |

---

## 2. Hugging Face 同类开源模型

在 [Hugging Face `decision-model` 分类](https://huggingface.co/models?other=decision-model&p=97&sort=trending)与路由生态中，与本课题最相近的模型主要分为三类：

| 模型 / 系列 | 参数规模与底座 | 核心能力与任务形式 | 参考价值 |
| :--- | :--- | :--- | :--- |
| [convaiinnovations/laya](https://huggingface.co/convaiinnovations/laya) 家族 | ModernBERT-large (421M) / [laya-multilingual](https://huggingface.co/convaiinnovations/laya-multilingual) mmBERT-base (322M) | 单次前向传播输出 `choice` / `score` / `noul` 校准概率，支持 100+ 语言 | 本项目底座；其 [laya-typed-decisions](https://huggingface.co/convaiinnovations/laya-typed-decisions) 展示了领域微调后准确率从 0.362 跃升至 0.766 |
| [harshagale/laya-erp-text2sql-rag-router](https://huggingface.co/harshagale/laya-erp-text2sql-rag-router) | 0.4B（Laya 微调） | 面向企业 ERP 场景，在 Text2SQL 与 RAG 之间做前置路由决策 | **最贴近当前垂直应用**：同为 Laya 企业路由微调，可对比标签设计与推理格式 |
| [palboy/laya-model-router](https://huggingface.co/palboy/laya-model-router) / [impacte/mimir-laya-router](https://huggingface.co/impacte/mimir-laya-router) | 0.3B–0.4B（Laya 微调） | 分别用于本地多规格模型路由（0.6B/4B/VL/Cloud）与本地知识库路由 | 展示了 Laya 在多目标路由与本地化部署中的社区实践 |
| [fastino/GLiNER2.5-Decide](https://huggingface.co/fastino/GLiNER2.5-Decide) / [GLiNER2.5-multi-Decide](https://huggingface.co/fastino/GLiNER2.5-multi-Decide) | DeBERTa-v3 / 1B（arXiv:2507.18546） | 非自回归队列动作与意图决策模型，通过结构化标签前缀在单次前向中输出校准概率 | **最直接的跨架构竞品**：在 [Jev Decision Index](https://huggingface.co/spaces/multimodalart/jev-decision-index) 榜单中与 Laya 同台评测，适合做横向基线 |
| [vllm-sr/Vela-2.0-0.3B](https://huggingface.co/vllm-sr/Vela-2.0-0.3B) / [vela3-fast](https://huggingface.co/vllm-sr/vela3-fast) / [d3-flash](https://huggingface.co/vllm-sr/d3-flash) | 0.15B–0.4B（Vela）/ 2B–26B（Decision 3.0） | [Semantic Router Labs](https://huggingface.co/vllm-sr) 开源的基础路由与决策模型系列，覆盖零样本分类、安全护栏与多模态路由 | 轻量级 Vela 系列（0.3B/0.4B）参数量与当前实验相近，适合对比推理延迟与零样本泛化性 |
| [katanemo/Arch-Router-1.5B](https://huggingface.co/katanemo/Arch-Router-1.5B) | 1.5B（生成式路由） | 根据领域与动作偏好将用户请求路由到最合适的下游模型或动作 | 若需对比“小型编码器决策头（~0.3B）”与“小参数生成式路由器（1.5B）”的精度-延迟权衡，是理想对照组 |

---

## 3. 对当前研究的落地建议

1. **建立横向对比基线**：在项目的 `data-v2` 测试集与边界诊断集上，引入 [fastino/GLiNER2.5-multi-Decide](https://huggingface.co/fastino/GLiNER2.5-multi-Decide) 和 [vllm-sr/vela3-fast](https://huggingface.co/vllm-sr/vela3-fast) 作为同量级（0.3B–0.4B）非自回归决策模型基线，重点对比校准误差（ECE）、延迟与低置信度回退率。
2. **细化 `clarify` 边界标注**：结合 [Clarify, Abstain or Answer?](https://arxiv.org/html/2605.25831v1) 的框架，严格区分“企业知识缺失（应走 `retrieve`）”与“指代/参数歧义（应走 `clarify`）”，避免将知识库覆盖盲区误标为澄清。
3. **关注长对话截断与校准策略**：[Laya 模型卡](https://huggingface.co/convaiinnovations/laya)及[底座论文](https://www.preprints.org/manuscript/202611.0781)指出默认 `head_max_len` 仅 256 tokens，且 `act_head` 信号较弱（当前冻结 `act_head` 并基于校准后置信度做 `skip` 门控的方案与官方结论一致）；后续进入长对话场景时，需重点评估 `max_len` 截断对多轮 `clarify` 恢复率的影响。
