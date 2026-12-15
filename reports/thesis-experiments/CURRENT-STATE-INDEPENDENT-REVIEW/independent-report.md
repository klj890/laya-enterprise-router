# 总体评价

**结论：修复后可合并。**这里的“合并”仅指当前开发研究记录与实验证据；**论文最终定稿、独立验收和生产晋级仍应阻断。**

当前证据链 overall 较完整，负结果保留充分，主要数值大多能回溯到原始 `result.json` 和逐请求明细。没有发现新的 P0，也没有发现当前 V3 仍存在此前那种已证实的跨分区 canonical 克隆、gold ID 参与检索排序、静默删除困难样本或 abstain 分母缩小。

但有四项重要问题：

1. V2 平均词法余弦在多个汇总文件中沿用了 V1 数值；
2. “不得在 RAG evaluation 上调优”的预登记与后续基于该面板选择检索候选之间存在字面冲突；
3. 现有数据审计没有测量固定历史措辞到动作的标签捷径，不能把 canonical 重复为零解释为语义独立；
4. manifest 和复现协议没有冻结全部原始明细及关键输入，所谓“严格完整性审计”覆盖范围有限。

本次为静态只读 review：未修改文件，未读取 `data-v3/test.jsonl` 或 challenge，未启动训练/MPS，也未重新执行完整回归。下述“核验”指当前文件之间的静态一致性和逐行归档核对，不等于重新运行实验。

---

# Strengths

1. **结构和解冻主数值与原始结果一致。**
   - E1/E2 三种子均值为 `0.44375 / 0.5229167`，配对差 `0.0791667`，家族 bootstrap 区间 `[0.0197917, 0.1354167]`：`reports/thesis-experiments/V4-STRUCTURE-V3/result.json:980-1001`。
   - frozen/unfrozen 为 `0.4791667 / 0.565625`，差 `0.0864583`，NLL 差 **`+0.1210820`**：`reports/thesis-experiments/V4-UNFREEZE-V3/result.json:1020-1034`。
   - 三组解冻均有 6 个目标 encoder tensor 改变、其余 132 个冻结 tensor 不变，且重载 NLL 一致，例如 `runs/e3_unfrozen-seed17-metadata.json:121-150`。

2. **没有静默改变主要评估分母。**
   - Recall 只在 gold-retrieve 上计算，并保留路由未检索的请求：`scripts/run_thesis_rag_evaluation.py:49-60`。
   - 校准 abstain 被视为未完成，仍保留在各 gold 类及总体分母中：`src/enterprise_router/protocol.py:122-150`。
   - 弱重合四种方法各保留 32 条明细；逐行核对确认 dense/lexical 并集为 15/32，hybrid 覆盖该并集。

3. **检索排序没有发现 gold 泄漏。**
   - lexical 只使用查询和文档 `content`：`src/enterprise_router/retrieval_strategies.py:22-50`。
   - dense 同样只编码查询和正文：`src/enterprise_router/local_rag.py:21-36`。
   - required ID 和 `answer_value` 只在评分、gold-conditioned 渲染阶段使用，不参与排序。

4. **校准协议的交叉拟合隔离正确。**
   - 按 scenario family 分折，温度折、策略折和评分折分离：`src/enterprise_router/thesis_calibration.py:57-87,114-147`。
   - 12 个单模型臂的 NLL 均下降，但全部仍有 4–6 个风险门槛失败；没有生成部署策略，这一结论与原始归档一致。
   - 门槛失败不是“校准已经成功”的反例，而是正确阻止了晋级。

5. **负结果和证据边界保存较好。**
   - RRF 不如 lexical、集成未稳定超过最佳单 seed、公开 AmbigQA 集成 E2 `0/45`、解冻 `3/45` 均被保留。
   - XRAG 94 条均因布局截断而不可评估，没有并入分母或总分。
   - 性能明确限定为 v4 validation 32 条、MPS FP32、小样本同机比较：`reports/thesis-experiments/PERFORMANCE-V3/conclusion.md:7-17`。
   - 最新回归归档的计数关系成立：`758 discovered - 27 excluded = 731 ran = 728 passed + 3 skipped`，且失败、错误为空：`reports/thesis-experiments/.weak-overlap-final-regression.json:2-56`。

---

# Declined to judge

- **人工语义唯一性和标签正确性：**2,240 条 V4 以及弱重合数据仍为 `pending_human`，不能代替独立人工复核。
- **真实企业泛化、生产成本节约和生产准入：**没有真实去标识企业请求及业务专家验收。
- **历史执行真实性：**空 `blocked_file_accesses` 和 `test_used=false` 是归档证据，不能仅凭当前工作树证明整个历史过程中从未发生其他形式的访问。
- **MPS 数值的独立复跑一致性：**本次未重跑模型；训练权重、检索输出和时延只核对归档及实现。
- **原始 P95 的独立重算：**性能目录只保存聚合值，没有逐个 warm sample 时延。
- **自然弱重合检索的代表性：**`misleading_surface` 明确向 decoy 注入查询原句，是人工对抗设计，不代表自然企业近邻分布：`src/enterprise_router/retrieval_weak_overlap_data.py:60-61`。

---

# P0

**无。**

当前没有发现会立即推翻全部已保存结果的正确性或安全缺陷。以下 P1 中，数值错版是已证实问题；历史措辞捷径的实际利用程度、协议中 “tune” 的原意则分别标为待验证或待确认。

---

# P1

## 1. 已证实：V2 平均词法余弦在汇总层沿用了 V1 数值

**位置：**

- `README.md:9`
- `reports/weak-overlap-summary.md:13`
- `reports/thesis-topic-analysis.md:464`
- `progress.json:851-852`
- 对照 `reports/thesis-experiments/WEAK-OVERLAP-DESIGN-AUDIT-V2/result.json:25-45`
- 对照 `reports/thesis-experiments/WEAK-OVERLAP-DESIGN-AUDIT-V1/result.json:3-9`

**证据：**

V2 设计审计明确记录：

```text
candidate.mean_cosine = 0.025727310630401685
```

而上述汇总文件写成约 `0.04026568`。后者正是 **V1** 的 `weak_overlap_mean_cosine`。

现有测试只对 V1 的 `0.040265...` 和 V2 的英文桥梁数做精确断言，没有断言 V2 均值：`tests/test_weak_overlap.py:51-58`，因此回归通过不能发现此错版。

**影响：**

这是跨 README、阶段总结、选题分析和机器可读进度文件的实质性证据不一致。它不改变“V2 重合低于旧压力集”的方向，也不改变 Recall，但会削弱论文数据表的可靠性。

**建议：**

将当前 V2 口径统一为 **0.0257273**；如同时保留 V1，必须显式写成两列，禁止共用 `weak_mean_lexical_cosine` 而不带版本。增加 V2 精确均值及汇总来源一致性测试，并同步更新 manifest。

---

## 2. 待确认协议原意：RAG evaluation 的“不得调优”与后续候选选择存在字面冲突

**位置：**

- `reports/thesis-experiments/PROTOCOL/protocol.json:100-104`
- `reports/thesis-next-stage-summary.md:72-76`
- `reports/thesis-experiments/ENSEMBLE-V1/protocol.json:15-20`

**证据：**

预登记 stop rule 包含：

```text
do not tune on public diagnostics or RAG evaluation rows
```

后续却基于既有 192 条 RAG evaluation：

- 将 lexical 保留为“优先候选”、RRF 不作为默认选择；
- 决定集成不作为默认部署策略；
- 在看过 paired comparison 后，将 lexical 加入 ensemble 方法范围，协议明确写作 `lexical added after the paired retrieval comparison`。

**影响：**

如果 “tune” 包括系统/方法选择，这属于自适应使用 evaluation 面板，原始 192 条就不能再作为独立确认证据。若原意仅是“不得调整路由权重、阈值或超参数”，则当前固定策略评估可能没有违约，但协议没有写清这一狭义定义。

后续 stress 和弱重合实验缓解了问题，但它们本身也是顺序开发面板，不能倒推原始 RAG 面板重新独立。

**建议：**

不要回改历史来声称预先独立。应：

1. 明确原始 192 条为**开发选择/假设生成面板**；
2. 说明 “tune” 是否包括检索方法选择；
3. 后续在新冻结数据上预注册候选及比较规则；
4. 保持所有原始 RAG 指标为开发证据，不作为未见测试。

---

## 3. 设计缺口已证实、实际利用待验证：没有测量历史措辞到动作的标签捷径

**位置：**

- `src/enterprise_router/dataset_v4.py:61-85`
- `src/enterprise_router/dataset_v4.py:104-118`
- `src/enterprise_router/dataset_v4.py:300-324`
- `reports/thesis-experiments/V4-DATA-V3/result.json:91-111`

**证据：**

每个 split 对 `retrieve`、`direct`、`live_tool`、`clarify` 各使用一套固定历史措辞，动作由这些历史直接生成。现有表面审计主要覆盖：

- 末轮标点；
- role sequence；
- `template_family + role_sequence`；
- keep 子集。

但没有训练/评估一个以**历史文本词语或字符 n-gram**为输入的跨 split 基线。canonical 检查也只证明特定归一化后完整对话不跨 split 重复。

**影响：**

“跨分区 canonical 重复为 0”不能排除模型通过“缺少正文”“完整制度”“实时接口”“两个候选对象”等固定语义线索完成动作分类。因此：

- E2 相对 E1 的提升是受控开发观察；
- 解冻的提升也是受控开发观察；
- 尚不能解释为模型获得了更一般的上下文反事实推理能力。

这不是已证实的跨分区泄漏，也不意味着模型一定依赖捷径；问题在于当前证据没有测量这一最重要的替代解释。

**建议：**

优先补一个无需新训练的简单基线：

- 仅使用历史文本的 keyword/char-ngram 分类器；
- train 拟合，validation/calibration 原样评估；
- 与末轮-only、history-only、full-state 基线并列；
- 分角色报告 keep/switch 和整族四项全对。

随后用独立作者、非固定动作措辞的家族验证。论文中应同时呈现整族全对均值：E1/E2/解冻仅约 **3.33% / 4.17% / 9.58%**，避免仅 headline 平均准确率。

---

## 4. 已证实：manifest 与复放协议未覆盖全部关键证据和输入

**位置：**

- `src/enterprise_router/thesis_evidence.py:101-135`
- `scripts/audit_thesis_experiments.py:40-47`
- `scripts/run_thesis_retrieval_comparison.py:141-176`
- `reports/thesis-experiments/RETRIEVAL-PAIRED-V1/protocol.json:9-22`
- `reports/thesis-experiments/ENSEMBLE-V1/protocol.json:8-30`

**证据：**

- manifest 强制且仅允许哈希 `protocol.json`、`result.json`、`conclusion.md`、`reproduce.sh`。
- `RETRIEVAL-PAIRED-V1` 在写入 manifest 后才创建 `runs/` 并写 24 个明细文件。
- paired retrieval 协议没有记录 RAG 数据 manifest 哈希或六臂固定动作文件哈希。
- ensemble 协议记录 checkpoint 路径模板和 Text2Vec 哈希，但没有冻结各路由 checkpoint、calibration 数据、RAG 数据及既有单臂校准结果的哈希。
- `as_of` 也没有进入检索协议。

**影响：**

当前没有发现明细被篡改，但：

- 修改 `runs/` 不会导致现有完整性审计失败；
- 固定动作或输入数据改变后，复放仍可能生成形式合法的新四件套；
- dense 的 `2/64` 防回归检查不能保护其他臂和其他指标。

因此“100 个目录通过严格完整性审计”只能解释为**核心四件套完整且哈希匹配**，不能解释为全部实验证据均已冻结。

**建议：**

- 所有输出落盘后再生成 manifest，并递归覆盖 `runs/`；
- 固定数据 manifest、动作文件、checkpoint、校准输入、代码版本和 `as_of` 哈希；
- 复放前验证输入哈希，而不仅是输出目录不存在；
- 文档明确区分“核心文件审计”和“全证据审计”。

---

# P2

## 1. V2 的机器可读来源元数据仍写成 V1

**位置：**

- `scripts/build_thesis_weak_overlap.py:39-54`
- `src/enterprise_router/retrieval_weak_overlap_data.py:84-86`
- `reports/thesis-experiments/WEAK-OVERLAP-DATA-V2/result.json:2-4`
- `reports/thesis-experiments/WEAK-OVERLAP-DATA-V2/protocol.json:1-4`

**证据与影响：**

V2 目录中仍保存：

```json
"dataset": "weak-lexical-overlap-v1"
"experiment": "WEAK-OVERLAP-DATA-V1"
```

请求中的 `scenario_author` 和 `generation_batch` 也仍含 `v1`。目录名和 `cross_answer_language=chinese` 可以消除部分歧义，但机器可读版本链不干净。

**建议：**

将版本、答案语言和 generation batch 作为显式构建参数；V1 保持不可变，V2 使用独立标识。

---

## 2. validation 同时用于模型/epoch/起点选择和配对区间，统计结论必须保持开发口径

**位置：**

- `reports/thesis-experiments/PROTOCOL/protocol.json:34-53`
- `scripts/run_thesis_structure_comparison.py:164-179`
- `reports/thesis-experiments/V4-STRUCTURE-V3/result.json:980-1001`

**证据与影响：**

最佳 epoch、E2 结构以及解冻用 E1 seed73 起点均由 validation NLL 选择，配对准确率区间也在同一 validation 上计算。区间以 80 个 family 为重采样单位，没有覆盖训练种子分布或独立测试采样。

报告已写明开发范围，因此不是结果造假；但论文不能把这些区间写成独立确认性显著性证据。

**建议：**

统一称为“当前三种子、当前 validation 上的家族 bootstrap 区间”；最终效应留给冻结候选后的独立数据。

---

## 3. 性能归档不足以独立复算 P95

**位置：**

- `reports/thesis-experiments/PERFORMANCE-V3/protocol.json:5-12`
- `reports/thesis-experiments/PERFORMANCE-V3/result.json:53-61`

**证据与影响：**

每模型只有 `samples=16` 及聚合 P50/P95/吞吐，没有原始 warm durations。E1 的 53.05 ms 换算正确，但无法从目录独立重算最近秩 P95，也难以评价运行波动。

**建议：**

保存逐请求时延、输入 ID、轮次和同步边界；增加独立重复运行。当前结果只适合“同机小样本观察”。

---

# 当前主要规律：证据支持程度

## 已支持，但仅限当前合成开发条件

- **E2 相对 E1：**三种子平均准确率提高 7.92 点，平均 NLL 也更低；不是所有种子、所有风险指标都改善。
- **末层解冻：**三组同 E1 seed73 起点、同 900 步配对中，平均准确率提高 8.65 点，但平均 NLL 增加 0.121082；不能写成概率质量同步改善。
- **温度缩放：**12 个单模型臂 OOF NLL 均下降，但没有任何臂满足全部风险门槛；没有正式部署校准。
- **原 RAG 面板的检索瓶颈：**dense oracle Recall@3 为 2/64，词法在当前 ID/高重合构造上达到 64/64。
- **词法收益有边界：**V2 为 dense 12/32、lexical 14/32、hybrid 15/32；跨语言 lexical 0/8。不存在普遍“lexical 优于 dense”的结论。
- **固定等权 RRF 可利用部分互补：**本批 hybrid 覆盖 dense–lexical 的 15 条并集，但这只是 32 条开发样本观察。
- **集成不是稳定增益：**部分指标高于单 seed 均值，但未稳定超过最佳单 seed，并接近三次路由成本。
- **公开迁移较弱：**AmbigQA 整组表现低；XRAG 不可评估，不能形成第二项公开结论。

## 只能作为条件性观察

- “近重复语义混淆是稠密检索主要瓶颈之一”：在当前近重复合成语料成立，真实企业原因分布未证实。
- “RRF 稀释词法优势”：仅对固定 `k=60`、两路等权和当前数据成立，不能外推到全部融合权重。
- “集成用于方差分析”：当前保存的是单 seed 均值、最佳值和集成结果，并没有系统的方差/分歧率指标。
- “公开分布与合成分布存在差异”：方向有支持，但公开整组全对与合成单请求准确率不是同一指标，不能直接比较差值大小。

## 尚未证实

- 真实企业语义泛化、实际成本降低、生产准入；
- E2 或解冻普遍优于其他结构；
- 已消除全部数据捷径或已具备可靠上下文推理；
- 校准后的风险—覆盖达到部署要求；
- 独立阅读理解、抗 decoy、开放生成质量；
- lexical 或 hybrid 的稳定跨语言收益；
- V2 是独立复现——它是在看过 V1 后修正同一批查询的开发迭代。

---

# gold-conditioned、公开诊断和性能边界

1. **gold-conditioned 渲染表述基本准确。**
   `render_answer` 先从 top-k 中筛选 required ID，再直接输出该文档的 `answer_value`：`src/enterprise_router/local_rag.py:74-82`。所以弱重合实验中答案正确数与 Recall 命中数相同，`citation_support_rate=1` 和 `unsupported_answer_rate=0` 不能解释为阅读器能力。

2. **公开诊断分母变化已披露，但只能视为能力代理。**
   AmbigQA 100→45 是保留具有不同标注解释的家族；XRAG 94 条全部截断淘汰并保持不可评估。没有发现把淘汰样本静默计入成功或失败，但这些转换后的子集不代表原公开数据集整体。

3. **V4 没有新建匹配的最终测试。**
   预登记明确 `test_created=false`：`reports/thesis-experiments/PROTOCOL/protocol.json:23-32`。如果未来用既有 `data-v3/test.jsonl` 评价 V4，应预先定义为**跨版本独立外部测试**，不能不加说明地称为 V4 同分布最终验收。

---

# 对论文可用性的判断

**适合：**

- 应用型、工程型论文的开题、方法章节和实验初稿；
- 以“合成反事实基准上的受控结构比较、有限解冻、风险校准失败与检索边界”为主线；
- 将 V1/V2 数据泄漏、V3 指标大幅下降、公开诊断失败和弱重合负结果作为研究方法与误差分析贡献。

**不适合当前直接定稿为：**

- 企业真实有效性验证；
- 已经解决三路路由或上下文推理；
- 已完成正式校准与独立验收；
- 已证明端到端 RAG 答案质量或成本收益。

建议论文将检索与集成作为辅助机制章节，不要让它们取代三路路由主问题。主结论应同时呈现平均准确率提升和低整族一致性、NLL 回退、公开失败及人工 `pending_human`。

---

# 下一阶段优先级

## 1. 先修正证据链，不增加模型实验

- 修正 V2 余弦及所有派生汇总；
- 明确 RAG evaluation 的开发选择地位与 “tune” 定义；
- 补齐输入、checkpoint、动作文件和 `runs/` 哈希；
- 保存性能原始时延。

## 2. 优先回答“模型是否只是识别固定历史措辞”

这是当前最有价值的研究缺口。先运行简单 history-only 表面基线，再决定是否需要更多结构或解冻实验。若简单基线已能解释大部分收益，继续训练的价值有限。

## 3. 建立独立语义证据，而不是继续扩充同作者模板

优先级建议：

1. 真实去标识企业请求，由业务专家标注；
2. 独立作者编写、另一标注者复核的合成场景；
3. 对现有数据做分层双人复核，保留争议、 adjudication 和一致率；
4. 新建独立上下文反事实及弱重合面板，避免复用 V1/V2 查询。

## 4. 候选稳定后再完成正式校准和一次性最终评估

当前所有开发臂仍未通过风险门槛，**不建议仅为了获得最终数字而提前拆封短测试**。先冻结任务定义、候选、阈值、测试 estimand 和代码，再执行一次评估；若继续修改，需新的独立数据。

## 5. 只有在论文需要端到端答案结论时，优先非-gold 阅读器评估

增加不读取 required ID 的证据选择和答案生成评价，报告 expired/decoy 误选率。否则保留 Recall 与 gold-conditioned 渲染即可，不必继续扩大“答案正确率”的含义。

## 不应优先

- 在同一 32 条弱重合数据上继续调 RRF 权重或追求单条样本领先；
- 增加更多同分布 seed 集成；
- 继续扩充固定动作措辞的模板训练；
- 在开发门槛仍失败时提前打开封存测试；
- 把 deterministic renderer 换成开放 LLM 后，将生成波动误认为路由机制收益；
- 继续增加实验轮数而不解决人工语义、独立最终数据和历史表面基线三个核心缺口。