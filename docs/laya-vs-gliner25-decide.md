# convaiinnovations/laya 与 fastino/GLiNER2.5-Decide 深度技术对比

> 调研日期：2026-11-28  
> 关联文档：[decision-model-literature-and-models.md](./decision-model-literature-and-models.md)

[convaiinnovations/laya](https://huggingface.co/convaiinnovations/laya) 与 [fastino/GLiNER2.5-Decide](https://huggingface.co/fastino/GLiNER2.5-Decide) 同属 **0.3B–0.4B 量级、单次前向传播、免自回归生成**的开源“System-1 决策模型”（均为 Apache 2.0 协议），但两者的设计哲学截然不同：**Laya** 围绕“**诚实概率与置信度门控**”构建，定位为低延迟微调基座；**GLiNER2.5-Decide** 源自统一信息抽取架构（[GLiNER2](https://arxiv.org/abs/2507.18546)），核心优势在于**零样本多任务分类精度**与**跨问题硬约束联合解码**。

## 1. 模型架构对比

| 维度 | [convaiinnovations/laya](https://huggingface.co/convaiinnovations/laya)（经典编码器线） | [fastino/GLiNER2.5-Decide](https://huggingface.co/fastino/GLiNER2.5-Decide) 家族 |
| :--- | :--- | :--- |
| **编码器底座与规模** | 英文版：`ModernBERT-large`（421M）；多语言版：[laya-multilingual](https://huggingface.co/convaiinnovations/laya-multilingual) `mmBERT-base`（322M，22 层，256k 词表） | 英文版：`DeBERTa-v3-large`（340M，24 层）；多语言版：[GLiNER2.5-multi-Decide](https://huggingface.co/fastino/GLiNER2.5-multi-Decide) `mDeBERTa-v3-base`（287M）；大尺寸版：`GLiNER2.5-Decide-1B`（Ettin 架构） |
| **输入编码方式** | 将状态（文本/JSON）与带 `[MASK]` 标记的选项提示分段拼接，按固定 `head_max_len` 切分选项预算与状态预算 | 采用 GLiNER2 结构化前缀，将任务与标签置于正文前：`([P] task ([L] label_1 [L] label_2 ...)) [SEP_STRUCT] [SEP_TEXT] 正文`（[CoreAI 导出说明](https://huggingface.co/coreai-community/GLiNER2.5-Decide-CoreAI)） |
| **决策头结构** | 从零训练的 **2 层 Transformer 决策头** + 选项 `[MASK]` 位置打分器 + `act/escalate` 门控头（本项目当前仅微调此部分约 14.77M 参数） | 提取每个 `[L]` 位置的隐藏状态，经轻量 **MLP 投影头（`1024→2048→1`）** 输出兼容性 logit；多任务场景下共享同一编码器与边界抽取头 |
| **原生决策原语** | 严格限定 3 种原语：`choice`（单选）、`score`（有序评分，返回期望值）、`noul`（布尔概率） | 支持单标签分类、**多标签分类（multi-label + 独立阈值）**、布尔问答、字符串形式的有序评分，并支持跨问题逻辑规则约束 |
| **多任务与约束能力** | 单次前向批处理多个独立问题，但不内置跨问题的逻辑约束求解 | 支持**约束联合解码（Constrained Joint Decoding）**：可声明蕴含、互斥、基数限制等规则（例如“检测到 prompt injection 则 safety 必须为 unsafe”），在可行组合中寻找联合最高分（[Fastino 官方博客](https://fastino.ai/blog/gliner-2-5-decide-open-weight-decision-model)） |
| **上下文与标签上限** | 英文默认 512（`head_max_len=192`）；多语言默认 1024（`head_max_len=256`，RoPE 可扩至 8,192）；但默认预算下 >20 个选项会严重挤占每选项 token 数（Banking77 77 类仅 0.425） | 分类常用 512 上限（边缘导出双图 `S=256 / 512`，上限约 32 标签）；[Hanno Labs 实测](https://huggingface.co/blog/Hanno-Labs/less-is-more-gliner25-decide-and-the-shape-of-a-de)显示其对冗余的候选描述长度敏感，过度拼接描述反而会拉低精度 |
| **推理延迟参考** | T4 GPU 单题 32.8 ms（多语言）/ 39.5 ms（英文），10 题批处理 72.3 ms（[Laya 模型卡](https://huggingface.co/convaiinnovations/laya)） | 64 token 两头 15 标签：T4 GPU 43.6 ms，V100 38.3 ms，48-vCPU Xeon 167.3 ms（[Fastino 官方博客](https://fastino.ai/blog/gliner-2-5-decide-open-weight-decision-model)） |

## 2. 训练目标对比：RLCD vs. 监督匹配

两者在训练范式上的核心分歧在于**是否将“概率校准”直接写入优化目标**：

### Laya：RLCD（Reinforcement Learning for Calibrated Decisions）
- **核心机制**：在[底座论文《From Laya to Vega》](https://www.preprints.org/manuscript/202611.0781)中，策略输出概率分布，探索阶段对 logit 施加零均值高斯噪声，奖励函数采用**严格适当评分规则（Strictly Proper Scoring Rules）**——分类/布尔题用 **Log Score + Spherical Score**，有序评分题用 **Ranked Probability Score（RPS，惩罚预测分布与真实等级的累积距离）**，更新采用带组均值基线的 REINFORCE（GRPO 风格）。
- **多轮建模**：针对多轮对话，采用严格前缀切片（第 $t$ 轮仅可见 $1..t$ 轮，防止未来信息泄漏）与 **TD($\lambda=1.0$)**（等价于蒙特卡洛回报）对齐最终对话结果。
- **论文消融结论**：作者在论文中明确报告，在**单步分类微调**上，RLCD 的策略梯度期望方向与软交叉熵回归一致且采样方差更大——在 `typed-decisions` 微调消融中，**纯监督软交叉熵达到了 0.790 准确率，高于 RLCD 的 0.7715**。RLCD 的核心价值在于**延迟反馈的多轮轨迹**与**带成本矩阵的门控训练**。
- **训练数据来源**：全部来自公开人工标注数据集（MNLI、BoolQ、CLINC150、HelpSteer2 软标签、Natural Instructions 等），刻意避免用大模型合成标签以防校准到教师模型的错误分布。

### GLiNER2.5-Decide：监督兼容性匹配（Supervised Matching）
- **核心机制**：继承 [GLiNER2](https://arxiv.org/abs/2507.18546) 家族的**文本-标签匹配监督目标**（非自回归序列预测），通过拉高正确标签与文本表示的兼容性得分、压低错误标签得分来训练：单标签任务走 Softmax 交叉熵，多标签任务走逐标签 Sigmoid 匹配（[GLiNER2.5-Decide 模型卡](https://huggingface.co/fastino/GLiNER2.5-Decide)）。
- **有序评分差异**：模型卡明确说明，其有序评分（如 `"0"` 到 `"10"`）在训练时**按普通独立离散类别处理**，损失函数并不感知 `"6"` 比 `"0"` 更接近 `"7"`，因此在序数任务上弱于 Laya 的 RPS 建模，微调时需额外监控 MAE。
- **零样本 vs. 微调表现**：借助 Fastino Data Agent 构造的多样化多任务训练数据，GLiNER2.5-Decide 的**开箱零样本能力明显强于 Laya**——在 Fastino 17 域 `fast-decisions` 基准上，GLiNER2.5-Decide 达 **60.2%**（多语言版 56.7%），而零样本 Laya Router 为 **46.6%**（[Fastino 基准](https://huggingface.co/fastino/GLiNER2.5-Decide)）。Laya 模型卡同样明确声明其基础权重零样本接近随机（`typed-decisions` 仅 0.362），微调后才跃升至 **0.766**。

## 3. 校准机制对比

| 校准维度 | Laya | GLiNER2.5-Decide |
| :--- | :--- | :--- |
| **训练期校准约束** | **强原生约束**：用严格适当评分规则替代准确率奖励（避免 0/1 奖励把概率推向极端的 0 和 1），并保留 HelpSteer2 等软标签分布 | **无专用校准损失**：依赖标准匹配监督产生的原始 Softmax/Sigmoid 分布，重点优化分类 exact-match 精度 |
| **开箱原始校准（ECE）** | **出厂仍偏过度自信**：英文底座原始均值 ECE 为 0.466，多语言为 0.314，官方明确警告不可直接信任未校准概率（[Laya 模型卡](https://huggingface.co/convaiinnovations/laya)） | 在 [DecisionBench](https://huggingface.co/blog/Hanno-Labs/anatomy-of-a-wrong-choice-gliner2-in-decisionbench) 中以 15-bin Top-label ECE 评估；微调后原始 Softmax ECE 可低至 0.039（[社区微调实测](https://huggingface.co/yannelli/gliner2.5-decide-code-review-decisions)） |
| **后处理校准方案** | **官方标准流程**：在独立校准集上按 `(question_type, option_count)` 拟合温度缩放（Temperature Scaling），不改变 argmax 排名，将均值 ECE 从 **0.466→0.081**（英文）和 **0.314→0.106**（多语言） | **推理层可选扩展**：官方推理默认输出原始概率与阈值截断；社区实践通常在验证集按 Log Loss 拟合每题温度 `softmax(log p / T)`（如将测试 ECE 从 **0.039→0.027**） |
| **拒答与不确定性门控** | 经典编码器版的 `act_head` 实测失效（AUROC 仅 **0.30**），官方建议直接用校准后置信度门控（AUROC **0.77**）；在 0.5/Vega 新架构中进一步引入**共形预测集（`prediction_set`）**、`abstain` 风险控制和 OOD 标记 `unbound` | 未内置共形预测集或 OOD 拒答原语，主要依靠**多标签阈值（`cls_threshold`）**、Top-1 置信度阈值以及**约束可行性标记（constraint-feasibility metadata）**来触发人工兜底 |

## 4. 对 `laya-enterprise-router` 项目的直接启发

1. **验证当前训练配方的合理性**：项目对 Laya 多语言版采用**冻结编码器 + 冻结 `act_head` + 监督交叉熵微调决策头 + 独立校准集拟合温度与保守 `skip` 阈值**，与《From Laya to Vega》论文的两个实证结论高度一致——单步分类下监督交叉熵不输 RLCD，且应弃用失效的 `act_head` 改用温度校准后的置信度门控。
2. **引入 `GLiNER2.5-multi-Decide` 的适用场景**：若后续企业路由需要**零样本快速扩展新标签**、**单次前向同时抽实体（如 Pod 名、工单号）+ 判路由**，或者需要**跨问题硬约束规则**（例如“识别到敏感权限词时强制禁止 `skip`”），`GLiNER2.5-multi-Decide`（287M，mDeBERTa-v3-base）是理想的对照组或替代方案。
3. **跨模型公平评测注意点**：在 `data-v2` 上对比两者时，需为 `GLiNER2.5-multi-Decide` 同样在独立 `calibration` 集上做温度缩放后再比较 ECE 与 `skip` 覆盖率，并且避免把冗长的标注指南直接拼接进正文（优先放在 schema 的 `label_descriptions` 或精简标签名），以防触发其长描述退化问题。
