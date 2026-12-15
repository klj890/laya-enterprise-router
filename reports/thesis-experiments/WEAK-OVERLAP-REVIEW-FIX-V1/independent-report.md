## 评审范围与证据性质

本次仅做**静态只读评审**：阅读了新增实现、指定开发测试、冻结数据、四种方法的归档明细及 conclusion/protocol。未修改文件，未读取保留测试，未执行测试、训练或 MPS 任务。

下文“已执行结果”均指仓库中已有的 `WEAK-OVERLAP-*` 归档，不表示我独立复跑过。归档数值内部一致，但模型执行、哈希和余弦数值未在本次重新计算。

## Strengths

1. **查询—标签在现有合成语料内基本唯一。**  
   每个请求只指定一个 `*-current` 证据；现行文档给出明确答案，失效文档只有统一的旧值，decoy 仅称“另有规定”而没有可回答查询的数值（`src/enterprise_router/retrieval_weak_overlap_data.py:56-70,91-92`）。静态检查未发现 decoy 同时是合理答案的情况。  
   但这种唯一性部分来自“decoy 不含答案”的构造，不等于人工确认的自然语义唯一性。

2. **检索排序没有使用 gold evidence ID 或 `answer_value`。**  
   lexical 只编码 `content`（`src/enterprise_router/retrieval_strategies.py:22-50`），dense 同样只编码查询和文档正文（`src/enterprise_router/local_rag.py:21-36`）。document ID 仅用于身份、去重和平票处理。四种策略沿用固定路径，RRF 两路等权、常数为 60（`src/enterprise_router/retrieval_strategies.py:53-69,80-107`），与 `WEAK-OVERLAP-V1/protocol.json:5-15` 一致。

3. **数据覆盖和 Recall 口径一致。**  
   冻结文件保留32个请求、96篇文档，分层为16/8/8；四个归档 run 均各有32条明细。Recall 使用请求的 `evidence_document_ids` 与返回 top-k ID 求交集（`scripts/run_thesis_rag_evaluation.py:51-60`），分层汇总使用从同一请求复制的 `required_document_ids`（`scripts/run_thesis_retrieval_stress.py:74-80`），未发现口径错位。

4. **归档中没有失效文档或 decoy 被错误完成为答案。**  
   四组共68条 completed 均引用 current 文档；dense 虽有16条 top-3 含 expired，但渲染时过滤了失效及非 required 文档（`src/enterprise_router/local_rag.py:74-82`）。这是 gold-conditioned 渲染保证的结果，不能解释为下游阅读器具备抗 decoy 能力。

5. **结果表和分层标签一致，结论范围总体克制。**  
   `stress_scope_label` 从实际请求动态生成标签（`scripts/run_thesis_retrieval_stress.py:21-22`）。总体15/15/19/19及各层数值与归档一致，lexical/hybrid 总体打平、各层互有高低，支持“本样本没有通用赢家”。`reports/weak-overlap-summary.md:47-52` 也明确限定合成开发、不声称真实企业效果或生产准入。

## Declined to judge

- **人工语义唯一性和自然代表性：**全部仍为 `pending_human`，不能代替独立人工标注，也不能判断这些模板和 decoy 是否代表真实企业近邻分布。
- **真实企业泛化：**没有真实去标识企业语料，现有结果不能支持此类结论。
- **独立运行真实性：**本次未复跑模型或审计，不能独立确认 MPS 输出、模型哈希及0.2713/0.0403的复算结果，只能确认归档内部一致。
- **自然弱重合性能：**`misleading_surface` 的 decoy 被显式注入查询原句（`retrieval_weak_overlap_data.py:60-61`），这是明确的反 lexical 对抗构造；适合作为表面干扰诊断，但无法据此判断自然企业数据中的方法优劣。

## P0

无。

## P1

### 1. cross_lingual 分层存在系统性的英文词面桥梁，不能干净隔离跨语言语义检索

**位置：**  
`src/enterprise_router/retrieval_weak_overlap_data.py:55-57`，以及 `:6,20-21,30,40-41`。

**证据与影响：**  
该层把 `answer_en` 直接拼入中文正文。8个样本中有6个英文答案词直接出现在英文查询中：

- `records`、`days`、`jobs`、`days`、`days`、`hours`。

因此查询虽然确为英文、文档主体确为中文，但这6例并非纯粹依靠跨语言语义匹配；英文答案单位为 lexical 和 hybrid 提供了直接字符二元组线索。尤其当前 hybrid 6/8、lexical 5/8 的差异只有一条请求，不能在该混杂因素下解释为明确的跨语言机制收益。

**修复建议：**  
保留 V1 作为“混合语言、含英文答案单位”的诊断记录，另建 V2：英文查询保持不变，正文和参考答案使用中文答案，或至少消除查询与正文英文实词的共享。重新执行设计审计及四种固定策略评分。  
**此项若要保持“干净跨语言比较”结论，需要重建数据并重跑四种方法；仅修改报告措辞则无需重跑，但必须降级结论。**

### 2. 弱重合设计审计的归档复现命令不会生成审计结果

**位置：**  
`reports/thesis-experiments/WEAK-OVERLAP-DESIGN-AUDIT-V1/reproduce.sh:1-3`；  
`reports/thesis-experiments/WEAK-OVERLAP-DESIGN-AUDIT-V1/protocol.json:1-4`。

**证据与影响：**  
`reproduce.sh` 只运行 `tests.test_weak_overlap`，这些测试并不计算0.2713或0.0403；协议也没有记录两个输入数据集的哈希或可执行审计入口。仓库中未找到生成该审计结果的脚本。因此，“新数据确实比旧压力集弱重合”的核心数值证据不能按归档命令独立重建。

**修复建议：**  
补充确定性离线审计脚本，固定两个输入数据集及其哈希，使用同一 `lexical_scores` 实现输出均值、范围，并最好按分层及 query-current/query-decoy 分别报告；让 `reproduce.sh` 实际调用该脚本。  
**只需重跑轻量审计，不需要重建数据或重跑模型。**

## P2

### 1. “答案正确率”应明确标为 gold-conditioned 渲染成功率

**位置：**  
`src/enterprise_router/local_rag.py:74-82`；  
`scripts/run_thesis_rag_evaluation.py:26-30`；  
`reports/weak-overlap-summary.md:25`。

**影响：**  
渲染器先从 top-3 中选择 gold required ID，再直接输出该文档的 `answer_value`，所以本实验中答案正确数必然等于 Recall@3 命中数，`unsupported_answer_rate=0` 也基本是构造结果。它不是独立的答案选择、阅读理解或抗误导指标。

**修复建议：**  
报告改称“Recall@3 / gold-conditioned 渲染成功率”，保留现有限制说明。若要评价错误完成风险，应增加不读取 gold ID 的答案选择器及 decoy/expired 误选率。改名无需重跑；新增阅读器评估则需要新实验。

### 2. 单样本差异不宜表述为已确立的条件性收益

**位置：**  
`reports/weak-overlap-summary.md:43,50`。

**影响：**  
跨语言 hybrid 6/8 对 lexical 5/8、中文释义 lexical 10/16 对 hybrid 9/16，均只差一个样本；当前没有配对区间，样本量也不足以支持稳定收益判断。

**修复建议：**  
改为“本批样本观察到的数值差异”，并利用现有逐请求配对明细补报家族配对 bootstrap/Wilson 区间。统计复算无需重跑模型。

### 3. 开发测试未覆盖本次关键数据风险

**位置：**  
`tests/test_weak_overlap.py:11-20,31-37`。

**影响：**  
测试只检查分层名称集合、policy term 不在查询中及查询 ASCII，不检查16/8/8精确数量，也不会发现英文答案词与英文查询重合。因此当前 cross_lingual 混杂可以在测试全部通过的情况下存在。

**修复建议：**  
增加精确分层计数、required ID 必须对应当前文档、目标正文语言及跨层英文实词重合检查；若保留混合语言设计，则把允许的词面桥梁明确写成数据合同。

## Assessment

**结论：修复后可合并。**

现有 V1 可以支持的表述是：

> 在这一组特定、待人工复核的合成开发压力样本上，四种固定策略的 Recall@3 为15/32、15/32、19/32、19/32，各分层互有高低，没有通用赢家。

它不能进一步证明真实企业泛化，也不足以确立稳定的跨语言 hybrid 收益。审计复现问题可独立修复；若要保留干净的跨语言机制比较，则必须新建修正版数据并重跑四种方法。`misleading_surface` 可继续作为明确标注的人工对抗层保留，但不应并入自然企业检索能力的推断。