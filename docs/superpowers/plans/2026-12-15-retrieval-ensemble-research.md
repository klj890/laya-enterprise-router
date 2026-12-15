# 检索机制与种子集成研究 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 用固定规则的检索与种子集成对照，验证 V3 回溯发现的近重复检索瓶颈和动作方差，并保存全部正负结论。

**Architecture:** 新建独立检索策略模块，复用既有稠密编码与确定性答案渲染；复用 RAG-E2E-V4 的既有路由动作隔离检索效果。新压力数据先冻结再评分。集成模块只实现三种子多数票和概率算术平均，不训练新权重。

**Tech Stack:** Python 3.13、项目 `.venv`、`PYTHONPATH=src`、PyTorch MPS FP32、本地 Text2Vec、unittest、既有 thesis evidence writer。

**Spec:** `docs/superpowers/specs/2026-12-15-retrieval-ensemble-design.md`

## Global Constraints

- 不读取 `data-v3/test.jsonl` 或 challenge；只使用 validation/calibration、既有 RAG 开发数据和公开诊断。
- 既有 RAG 请求、文档、路由动作、标签、评价分母和风险门槛保持不变。
- 排序不得读取 gold evidence ID、领域标签或 answer_value；RRF 常数固定 60，两路排名权重均为 1。
- 集成固定 seeds 42/17/73，平票选择 retrieve，概率算术平均；不按结果调整规则。
- 新压力场景在评分前冻结并保留所有困难样本，人工状态为 `pending_human`。
- 每项实验保存 `protocol.json`、`result.json`、`conclusion.md`、`reproduce.sh`、`manifest.json`。
- 不新增依赖、不新增训练、不提交或推送；使用主会话执行，最终由 K3.1 Pro 独立复核。

## Review Focus

- 有效期过滤在排序后发生：Task 1 测试现行文档不被失效近重复挤出。
- gold evidence ID 或 answer_value 泄漏进排序：Task 1 用篡改标签不改变排名的测试，Task 2 检查输入接口。
- 无 ID 样本被静默丢弃：Task 3 要求 no-ID、误导 ID 全量保留并分别报告。
- 平票规则事后改变或集成只报最佳 seed：Task 4 固定 retrieve 平票并同时报告均值和最佳值。
- 零检索调用产生虚假时延样本：Task 2/4 复用现有 `evaluate_arm`，零调用为 0 秒、P95 为 `null`。

---

### Task 1: 有效期与词法/稠密混合检索策略

**Files:**
- Create: `src/enterprise_router/retrieval_strategies.py`
- Create: `tests/test_retrieval_strategies.py`

**Interfaces:**
- `retrieve_with_strategy(query, documents, model, tokenizer, k=3, strategy="dense", as_of="2026-12-14") -> list[dict]`
- `lexical_scores(query, documents) -> list[float]`：NFKC/casefold 后字符二元组 TF-IDF 余弦。
- `reciprocal_rank_fusion(dense_ranked, lexical_ranked, k=3) -> list[dict]`：固定 `1/(60+rank)` 求和。
- strategy 仅允许 `dense`、`valid_dense`、`lexical`、`hybrid`；除 dense 外均先按 as_of 过滤。

- [ ] **Step 1: 写失败测试**

```python
def test_hybrid_keeps_current_near_duplicate_and_needs_no_gold_fields():
    docs = [
        {"document_id": "expired", "content": "RAG-TE-00最低容量为8 GiB", "valid_to": "2020-12-31"},
        {"document_id": "current", "content": "RAG-TE-00最低容量为24 GiB", "valid_to": None},
    ]
    for doc in docs:
        doc["answer_value"] = "DO-NOT-USE"
    ranked = reciprocal_rank_fusion(docs[::-1], docs, k=1)
    assert ranked[0]["document_id"] == "current"

def test_validity_is_applied_before_dense_ranking():
    result = retrieve_with_strategy("RAG-TE-00", docs, object(), object(), strategy="valid_dense")
    assert result[0]["document_id"] == "current"
```

另测空索引、非法 k/策略、无 ID 自然文本、重复 ID、无效日期、RRF 平票确定性、lexical 不要求模型，以及修改 evidence_document_ids/answer_value 不改变排序。

- [ ] **Step 2: 验证失败**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_retrieval_strategies -v`
Expected: 模块不存在而 FAIL。

- [ ] **Step 3: 实现最小策略模块**

稠密全量排名复用 `local_rag.retrieve_evidence(..., k=len(documents))`，仅 dense/valid_dense/hybrid 调用模型；词法排名使用文档内字符二元组 TF-IDF，RRF 并列按 document_id 确定性排序。不得引入 gold 字段。

- [ ] **Step 4: 验证通过**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_retrieval_strategies tests.test_local_rag -v`
Expected: 新测试及既有 RAG 渲染测试全绿。

---

### Task 2: 既有 RAG 的固定路由配对检索实验

**Files:**
- Create: `scripts/run_thesis_retrieval_comparison.py`
- Create: `tests/test_thesis_retrieval_comparison.py`
- Create: `reports/thesis-experiments/RETRIEVAL-PAIRED-V1/{protocol.json,result.json,conclusion.md,reproduce.sh,manifest.json}`

**Interfaces:**
- `load_saved_actions(path) -> dict[str, list[str]]`：读取 RAG-E2E-V4 六臂预测，不重新推理路由器。
- `summarize_methods(result) -> dict`：按 method×arm 输出 Recall@1/3、答案正确率、调用数与时延，并对 oracle Recall@3 做场景家族 bootstrap。

- [ ] **Step 1: 写失败测试**

```python
def test_saved_actions_preserve_all_six_arms_and_rows():
    actions = load_saved_actions(Path("reports/thesis-experiments/RAG-E2E-V4/runs"))
    assert set(actions) == {"always_retrieve", "always_skip", "oracle", "run3", "structure", "unfreeze"}
    assert all(len(rows) == 192 for rows in actions.values())
```

测试动作缺失/重复 ID 被拒绝、方法列表固定、无检索调用 P95 为 null、基线 oracle Recall@3 复算为 2/64。

- [ ] **Step 2: 先失败后实现**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_thesis_retrieval_comparison -v`
Expected: 接口不存在而 FAIL，完成后 PASS。

- [ ] **Step 3: 执行四方法×六臂实验**

Run:

```bash
PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python \
  scripts/run_thesis_retrieval_comparison.py \
  --data-dir data-thesis-rag --actions-dir reports/thesis-experiments/RAG-E2E-V4/runs \
  --semantic-model /Users/wangtao/.cache/huggingface/hub/models--shibing624--text2vec-base-chinese/snapshots/183bb99aa7af74355fb58d16edf8c13ae7c5433e \
  --device mps --output reports/thesis-experiments/RETRIEVAL-PAIRED-V1
```

Expected: dense 复现基线，其他三臂仅改变检索；保存逐请求结果和家族区间。即使增益为零或负也保存结论。

---

### Task 3: 无标识与误导性标识压力验证

**Files:**
- Create: `src/enterprise_router/retrieval_stress_data.py`
- Create: `scripts/build_thesis_retrieval_stress.py`
- Create: `scripts/run_thesis_retrieval_stress.py`
- Create: `tests/test_retrieval_stress.py`
- Create: `data-retrieval-stress/{documents.jsonl,evaluation.jsonl,annotation-review.jsonl,manifest.json}`
- Create: `reports/thesis-experiments/RETRIEVAL-STRESS-V1/{protocol.json,result.json,conclusion.md,reproduce.sh,manifest.json}`

**Interfaces:**
- `build_stress_benchmark() -> (documents, requests)`：至少 24 个 retrieve 家族，包含 no-ID、误导 ID、现行/失效近重复、中英文自然表达。
- 压力评分复用 Task 1 四种策略，按 no-ID/misleading-ID 分层报告，不过滤任何请求。

- [ ] **Step 1: 写覆盖和负向测试**

```python
def test_stress_keeps_no_id_and_misleading_id_families():
    documents, requests = build_stress_benchmark()
    assert len(requests) >= 24
    assert {row["stress_type"] for row in requests} >= {"no_id", "misleading_id"}
    assert all(row["gold_action"] == "retrieve" for row in requests)
    assert all(row["review_status"] == "pending_human" for row in requests)
```

测试文档 ID/请求 ID 唯一、所需证据存在、每个家族含现行与失效近重复、无 gold 字段进入排序输入、构建结果逐字节可复现。

- [ ] **Step 2: 先失败后实现并冻结数据**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_retrieval_stress -v`
Expected: 构建接口不存在而 FAIL，完成后 PASS。

Run: `PYTHONPATH=src .venv/bin/python scripts/build_thesis_retrieval_stress.py --output data-retrieval-stress`
Expected: 评分前生成 manifest 和哈希，不读取模型输出。

- [ ] **Step 3: 执行压力对照并保存结论**

Run: `PYTHONPATH=src:scripts .venv/bin/python scripts/run_thesis_retrieval_stress.py --data-dir data-retrieval-stress --output reports/thesis-experiments/RETRIEVAL-STRESS-V1 --device mps`
Expected: 分层保留全部结果；若方法只在 ID 子集有效，明确记为条件性收益。

---

### Task 4: 固定三种子集成评价

**Files:**
- Create: `src/enterprise_router/seed_ensemble.py`
- Create: `scripts/run_thesis_ensemble_evaluation.py`
- Create: `tests/test_seed_ensemble.py`
- Create: `reports/thesis-experiments/ENSEMBLE-V1/{protocol.json,result.json,conclusion.md,reproduce.sh,manifest.json}`
- Create: `reports/thesis-experiments/PUBLIC-ENSEMBLE-V1/{protocol.json,result.json,conclusion.md,reproduce.sh,manifest.json}`

**Interfaces:**
- `majority_actions(predictions, labels=("retrieve","skip","clarify")) -> list[str]`：每请求三票，平票取 labels 首项 retrieve。
- `mean_probabilities(probability_rows) -> list[list[float]]`：逐请求三模型概率算术平均。
- 分别评估 E2 与 E3-unfrozen 的 calibration、RAG 和公开诊断；同时给单种子均值与最佳单 seed。

- [ ] **Step 1: 写失败测试**

```python
def test_majority_and_retrieve_tie_break_are_fixed():
    rows = [["skip", "clarify", "skip"], ["skip", "clarify", "retrieve"]]
    assert majority_actions(rows) == ["skip", "retrieve"]

def test_mean_probabilities_does_not_use_gold_action():
    result = mean_probabilities([[[1, 0, 0], [0, 1, 0], [0, 0, 1]]])
    assert result == [[1/3, 1/3, 1/3]]
```

测试非三票、长度不齐、非法概率、NaN、空输入；validation 投票复算 E2 173/320、E3-unfrozen 198/320；均值和最佳单 seed 均保留。

- [ ] **Step 2: 先失败后实现**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_seed_ensemble -v`
Expected: 接口不存在而 FAIL，完成后 PASS。

- [ ] **Step 3: 执行 calibration、RAG 与公开集成**

对每种结构顺序推理 seeds 42/17/73，概率平均后复用 `cross_fitted_calibration`；RAG 使用固定投票和当前最优 hybrid 检索，另保留 dense 对照。公开缺失 seed 先由既有 `run_thesis_public_diagnostics.py` 评分，再按相同 family 聚合投票，不重排或删除家族。

Expected: 保存动作质量、NLL、门槛、RAG 调用与答案、公开逐角色结果和三次推理成本。若集成不胜最佳单 seed，结论明确记录。

---

### Task 5: 独立复核、完整回归与阶段总结

**Files:**
- Modify: `README.md`
- Modify: `reports/thesis-topic-analysis.md`
- Modify: `progress.json`
- Create: `reports/thesis-next-stage-summary.md`

- [ ] **Step 1: 运行完整回归与证据审计**

Run: `PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/verify_research_development.py --output reports/thesis-experiments/.next-stage-regression.json`
Run: `PYTHONPATH=src .venv/bin/python scripts/audit_thesis_experiments.py --root reports/thesis-experiments --output reports/thesis-experiments/audit-next-stage.json`
Expected: 无失败、无保留输入访问，所有新实验四件套和结论文段完整。

- [ ] **Step 2: 独立复核**

由 K3.1 Pro reviewer 检查 gold 泄漏、样本删除、规则事后调整、配对分母、集成平票、时延口径及结论与原始结果一致性。P0/P1 先以失败测试驱动修复，P2 记录限制。

- [ ] **Step 3: 保存阶段研究结论**

总结哪些规律得到支持、哪些只在特定数据条件成立、哪些被否定，以及下一轮是否值得训练。更新 README、选题分析和 progress.json；短测试继续封存，不声称最终验收。
