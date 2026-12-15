# 证据链修复与历史表面基线 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 修正独立评审发现的证据链缺口，并用固定 history-only 表面基线检验模型的上下文反事实表现是否能被简单措辞分类解释。

**Architecture:** 先做文档与版本修复，再以纯 Python TF-IDF 类别质心实现三种输入视图基线。随后扩展证据 manifest 以覆盖递归明细和关键输入，最后重测并保存原始性能样本及独立复核。

**Tech Stack:** Python 3.13、项目 `.venv`、`PYTHONPATH=src`、现有 runtime/protocol/evidence helpers、MPS FP32、unittest。

**Spec:** `docs/superpowers/specs/2026-12-15-evidence-history-baseline-design.md`

## Global Constraints

- 不读取 `data-v3/test.jsonl` 或 challenge，不打开最终校准或最终验收。
- 原始 RAG evaluation 明确为开发选择面板，不能改称独立确认。
- 基线只拟合 train，固定字符 2–4 gram TF-IDF 类别质心，LABELS 顺序 retrieve/skip/clarify 不变。
- 新 manifest 必须允许并验证核心四件套之外的递归明细哈希，所有输出落盘后生成。
- 不新增依赖、不提交或推送，主会话执行，最终由 K3.1 Pro 独立复核。

## Review Focus

- V2 数值继续误用 V1：Task 1 断言 0.025727310630401685 及版本元数据。
- history 与末轮视图混用或 calibration 参与拟合：Task 2 测试文本视图与 train-only IDF。
- 明细修改后审计仍通过：Task 3 测试递归哈希变化和必需核心键缺失拒绝。
- 性能只有聚合值：Task 4 测试每个 warm/并发样本含输入 ID、秒数与同步边界。
- 表面高分被解释为语义推理：Task 2/5 必须同时报告整族全对和限制。

---

### Task 1: 修正 V2 数值、版本和开发选择口径

**Files:**
- Modify: `scripts/build_thesis_weak_overlap.py`
- Modify: `src/enterprise_router/retrieval_weak_overlap_data.py`
- Modify: `README.md`
- Modify: `reports/weak-overlap-summary.md`
- Modify: `reports/thesis-topic-analysis.md`
- Modify: `reports/thesis-next-stage-summary.md`
- Modify: `progress.json`
- Modify: `reports/thesis-experiments/WEAK-OVERLAP-DATA-V2/{protocol.json,result.json,manifest.json}`
- Modify: `reports/thesis-experiments/PROTOCOL/protocol.json`
- Test: `tests/test_weak_overlap.py`

**Interfaces:**
- `build_weak_overlap_benchmark(cross_answer_in_english=True, version="v1")`；V2 使用 `version="v2"` 和 `weak-overlap-v2-20261215`。
- V2 平均余弦固定为 `0.025727310630401685`，V1 保留为 `0.040265679571036946`。

- [ ] **Step 1: 写失败测试**

```python
def test_v2_metadata_and_mean_are_explicit():
    _, requests = build_weak_overlap_benchmark(cross_answer_in_english=False, version="v2")
    assert all(row["generation_batch"] == "weak-overlap-v2-20261215" for row in requests)
    result = audit_datasets(Path("data-retrieval-stress"), Path("data-weak-overlap-v2"))
    assert result["candidate"]["mean_cosine"] == 0.025727310630401685
```

- [ ] **Step 2: 先失败后实现**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_weak_overlap -v`
Expected: version 参数或 V2 精确均值断言失败，修正后通过。

- [ ] **Step 3: 同步文档与证据**

将 RAG evaluation 标记为开发选择/假设生成面板，说明 tune 包括检索方法选择；V2 的 dataset/experiment/generation_batch 使用独立 V2 标识。同步相关 manifest 哈希，不改 V1 原始文件。

---

### Task 2: history-only 表面基线

**Files:**
- Create: `src/enterprise_router/history_baselines.py`
- Create: `scripts/run_thesis_history_baseline.py`
- Create: `tests/test_history_baselines.py`
- Create: `reports/thesis-experiments/HISTORY-SURFACE-BASELINE-V1/{protocol.json,result.json,conclusion.md,reproduce.sh,manifest.json}`

**Interfaces:**
- `state_text(row, view) -> str`，view 为 final_only/history_only/full_state。
- `fit_centroid(rows, view, ngram_min=2, ngram_max=4) -> dict`：只用 train 的 IDF 和类别质心。
- `predict_centroid(model, rows, view) -> list[str]`：固定 LABELS 平票顺序。
- 输出 validation/calibration 的动作、角色、整族全对、switch/keep 和既有模型对照。

- [ ] **Step 1: 写失败测试**

```python
def test_history_view_excludes_final_turn_and_fit_uses_train_only():
    row = {"state": [{"content": "历史正文"}, {"content": "末轮问题"}]}
    assert state_text(row, "history_only") == "历史正文"
    model = fit_centroid([{**row, "gold_action": "retrieve"}], "history_only")
    assert "末轮" not in json.dumps(model, ensure_ascii=False)
```

测试空状态、非法视图、未知标签、单字符文本、NaN/空质心、平票 retrieve，以及 validation/calibration 只读不拟合。

- [ ] **Step 2: 先失败后实现**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_history_baselines -v`
Expected: 模块不存在而 FAIL，完成后 PASS。

- [ ] **Step 3: 执行基线并保存结论**

Run: `PYTHONPATH=src .venv/bin/python scripts/run_thesis_history_baseline.py --data-dir data-v4 --output reports/thesis-experiments/HISTORY-SURFACE-BASELINE-V1`
Expected: 固定三种视图在 validation/calibration 原样评分，保存逐请求预测、整族指标和模型对照；不读取测试或修改模型。

---

### Task 3: 递归明细与关键输入哈希

**Files:**
- Modify: `src/enterprise_router/thesis_evidence.py`
- Modify: `scripts/audit_thesis_experiments.py`
- Create: `scripts/freeze_thesis_research_inputs.py`
- Modify: `scripts/run_thesis_retrieval_comparison.py`
- Modify: `scripts/run_thesis_ensemble_evaluation.py`
- Modify: `scripts/run_thesis_retrieval_stress.py`
- Test: `tests/test_thesis_experiment_audit.py`

**Interfaces:**
- `refresh_manifest(target) -> dict`：在全部输出落盘后递归计算除 manifest.json 外所有文件 SHA-256，保留核心四件套必需键。
- 审计要求核心键为子集并验证全部列出文件，不再拒绝合法递归明细键。
- `freeze_thesis_research_inputs.py` 为 paired retrieval、ensemble、weak V2 记录输入数据、动作、checkpoint、as_of 和校准输入哈希。

- [ ] **Step 1: 写失败测试**

```python
def test_manifest_covers_nested_runs_and_detects_mutation():
    refresh_manifest(target)
    nested = json.loads((target / "manifest.json").read_text())
    assert "runs/detail.jsonl" in nested["sha256"]
    (target / "runs/detail.jsonl").write_text("changed")
    with self.assertRaisesRegex(ValueError, "hash"):
        audit_experiment_tree(target)
```

- [ ] **Step 2: 先失败后实现**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_thesis_experiment_audit -v`
Expected: 递归哈希与输入缺失检查失败，完成后通过。

- [ ] **Step 3: 冻结当前关键实验**

Run: `PYTHONPATH=src .venv/bin/python scripts/freeze_thesis_research_inputs.py --root reports/thesis-experiments`
Expected: paired/ensemble/weak V2 协议含输入哈希和 as_of，所有当前实验 manifest 递归覆盖明细；不改 result 数值。

---

### Task 4: 保存原始性能样本

**Files:**
- Modify: `scripts/run_thesis_performance.py`
- Modify: `tests/test_thesis_performance.py`
- Create: `reports/thesis-experiments/PERFORMANCE-V4/{protocol.json,result.json,conclusion.md,reproduce.sh,manifest.json}`

**Interfaces:**
- 每模型保存 `samples: {cold, first, warm, concurrency}`；warm 和并发逐样本含 request_id、total_seconds、inside_seconds、queue_seconds、round 和同步边界。
- 原聚合字段保持可读，新增原始样本用于独立重算 P95。

- [ ] **Step 1: 写失败测试**

```python
def test_raw_sample_schema_preserves_id_and_synchronization():
    sample = raw_sample("request-1", .2, .15, "warm", 1)
    assert sample["request_id"] == "request-1"
    assert sample["queue_seconds"] == .05
    assert sample["synchronize"] is True
```

- [ ] **Step 2: 先失败后实现并重测**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_thesis_performance -v`
Expected: raw_sample 不存在而 FAIL，完成后 PASS。

Run: `PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/run_thesis_performance.py --data-dir data-v4 --device mps --levels 1,4,8 --limit 32 --model run3=checkpoints/run-3 --model e1=checkpoints/thesis-v4-e1-seed73 --model e2=checkpoints/thesis-v4-e2-seed42 --model frozen73=checkpoints/thesis-v4-e3_frozen-seed73 --model unfrozen42=checkpoints/thesis-v4-e3_unfrozen-seed42 --model unfrozen17=checkpoints/thesis-v4-e3_unfrozen-seed17 --model unfrozen73=checkpoints/thesis-v4-e3_unfrozen-seed73 --rag-result reports/thesis-experiments/RAG-E2E-V4/result.json --output reports/thesis-experiments/PERFORMANCE-V4`
Expected: 保存全部逐样本时延、输入 ID、轮次和同步边界，并用原始样本重算聚合 P95。

---

### Task 5: 独立复核与总结

**Files:**
- Modify: `README.md`
- Modify: `reports/thesis-topic-analysis.md`
- Modify: `progress.json`
- Create: `reports/evidence-history-baseline-summary.md`

- [ ] **Step 1: 完整验证**

Run: `PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/verify_research_development.py --output reports/thesis-experiments/.evidence-history-regression.json`
Run: `PYTHONPATH=src .venv/bin/python scripts/audit_thesis_experiments.py --root reports/thesis-experiments --output reports/thesis-experiments/audit-evidence-history.json`
Expected: 全量测试通过、无保留访问、所有新实验结论非空和递归哈希匹配。

- [ ] **Step 2: 独立复核**

由 K3.1 Pro reviewer 检查 V2 数值、开发选择口径、history-only 是否只拟合 train、递归哈希、原始 P95 和结论边界。P0/P1 先测试驱动修复，P2 记录限制。

- [ ] **Step 3: 保存研究结论**

明确 history-only 能否解释模型表现、后续是否仍需新训练，以及独立语义证据优先级。短测试继续封存，不声称真实企业推理、正式校准或最终验收。
