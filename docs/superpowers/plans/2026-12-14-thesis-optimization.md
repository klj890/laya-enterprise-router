# 企业 RAG 三路路由研究优化 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在短测试继续封存的前提下，优化上下文反事实数据、三路模型泛化、风险权衡和本地 RAG 证据链，并为每次实验保存可复现研究结论。

**Architecture:** 先构建包含同末轮多历史、干扰保持、证据有效性和工具/直接处理对照的 v4 开发数据，再做表面捷径审计与直接三分类、因子化双头、有限解冻的公平对照。随后以开发候选完成交叉拟合校准、本地虚构知识库 RAG 和公开能力诊断。本计划只形成阶段研究结论，不执行最终短测试或生产准入。

**Tech Stack:** Python 3.13、项目 `.venv`、`PYTHONPATH=src`、PyTorch 2.11 MPS FP32、Laya 0.3.21、Transformers 5.17、NumPy、FastAPI、本地 Text2Vec、unittest。

**Spec:** `reports/thesis-topic-analysis.md`

## Global Constraints

- 固定标签及顺序为 `retrieve / skip / clarify`；训练和模型选择只读 train/validation，开发校准只读 calibration。
- `data-v3/test.jsonl` 在整个优化阶段保持封存，本计划不得创建读取它的命令；测试访问审计必须覆盖直接打开和间接库调用。
- v4 只创建 train、validation、calibration，不创建 test；压力集、R162、自由对话及公开诊断不得回流训练。
- 所有企业文档和场景均标记为虚构合成数据，不声称真实客户记录、企业生产效果或真实金额节省。
- 使用项目 `.venv` 和 `PYTHONPATH=src`；本地训练与真实模型冒烟在宿主机 MPS、FP32 上执行，不静默切换设备或精度。
- 本地算力不足或公开数据/模型下载过慢时，可在 Google Cloud 创建成本可控的实验计算与存储资源；记录区域、机型/GPU、镜像、精度、运行时长、资源身份和实测费用，实验后停止或释放不再需要的资源。该授权不包含付费模型 API 或生产部署。
- 云端实验遵守相同的数据分区、模型选择、证据和结论保存规则；不上传凭据、私人文件、封存测试分区或真实客户记录，清理资源前同步复现证据。
- 不调用付费模型 API，不新增框架依赖；公开数据仅通过公开只读 HTTP 获取并记录版本、许可和文件哈希。
- 每个实验必须立即保存 `protocol.json`、`result.json`、`conclusion.md`、`reproduce.sh`；失败也保存失败结论，不能只留控制台日志。
- 原始权重存放在被 Git 忽略的 `checkpoints/`；提交只包含代码、小型证据、报告和复现材料。
- 本轮以研究优化为目标，不因交稿压力提前做最终测试；长请求与候选 LLM 选择不阻塞本轮。

## Review Focus

- 测试或旧压力集提前进入训练：Task 1、Task 2 用文件访问审计、来源黑名单和完整家族隔离测试。
- 反事实样本表面同构：Task 2 检查同末轮多历史、标点/编号与标签独立、直接和工具两类 `skip` 的多轮覆盖。
- 全弃权被误报为安全：Task 6 测试全 `abstain` 时未完成率为 100%，retrieve 召回为 0。
- 空检索、错误版本和无依据回答：Task 5 测试空索引、失效条款、错误文档和不支持答案的引用。
- 公开诊断空集与筛选偏差：Task 7 测试零有效家族时返回 `not_evaluable`，保留全部淘汰原因。
- 确定性生成器被误写成 LLM：Task 5 的结果和结论必须声明 `generator_type=deterministic_evidence_renderer`。

---

### Task 1: 研究协议、证据目录与结论生成器

**Files:**
- Create: `src/enterprise_router/thesis_evidence.py`
- Create: `scripts/freeze_thesis_optimization_protocol.py`
- Create: `tests/test_thesis_evidence.py`
- Create: `reports/thesis-experiments/PROTOCOL/{protocol.json,result.json,conclusion.md,reproduce.sh}`

**Interfaces:**
- `write_experiment(root, experiment_id, protocol, result, conclusion, reproduce_command) -> None`
- `conclusion` 固定包含非空 `summary`、`evidence_scope`、`decision`、`limitations`。
- `reserved_input(path) -> bool` 识别 test/challenge、旧压力集和禁止回流的公开诊断。

- [ ] **Step 1: 写失败测试**

```python
def test_conclusion_is_mandatory(tmp_path):
    with self.assertRaises(ValueError):
        write_experiment(tmp_path, "X", {}, {}, {"summary": "only"}, "true")

def test_reserved_inputs_are_blocked():
    assert reserved_input("data-v3/test.jsonl")
    assert reserved_input("scripts/free_dialogue_cases.py")
```

- [ ] **Step 2: 验证测试先失败**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_thesis_evidence -v`  
Expected: FAIL，原因是模块和函数尚不存在。

- [ ] **Step 3: 实现证据写入器与输入边界**

实现新目录排他创建、UTF-8 JSON、SHA-256 清单、结论 Markdown 和复现脚本。结论必须写清观察结果、证据范围、保留/晋级/停止决定和限制，禁止只生成“实验完成”。另测空结论、非法路径、重复实验 ID、失败状态和缺失复现命令。

- [ ] **Step 4: 冻结优化协议并保存结论**

协议固定 v4 家族规模、模型训练预算、种子 42/17/73、E3 同起点 900 步配对、风险门槛、开发校准和停止规则。短测试仅引用 `data-v3/manifest.json` 已有哈希，不读取测试内容。

- [ ] **Step 5: 运行测试与协议构建**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_thesis_evidence -v`  
Run: `PYTHONPATH=src .venv/bin/python scripts/freeze_thesis_optimization_protocol.py --output reports/thesis-experiments/PROTOCOL`  
Expected: 测试通过，协议和协议研究结论落盘。

---

### Task 2: v4 上下文反事实数据与训练前捷径审计

**Files:**
- Create: `src/enterprise_router/dataset_v4.py`
- Create: `scripts/build_thesis_v4.py`
- Create: `scripts/audit_thesis_v4.py`
- Create: `tests/test_thesis_v4.py`
- Create: `data-v4/{train.jsonl,validation.jsonl,calibration.jsonl,manifest.json,disputes.json,annotation-review.jsonl}`
- Create: `reports/thesis-experiments/V4-DATA/{protocol.json,result.json,conclusion.md,reproduce.sh}`

**Interfaces:**
- `build_family(domain, family_index, split) -> list[dict]` 每个家族返回四条：同一末轮在三种历史下分别要求 R/S/C，第四条加入无关历史并保持其中一种动作，保持动作按家族轮换。
- 规模为 train 400 家族/1600 行、validation 80 家族/320 行、calibration 80 家族/320 行；四领域分别占 100/20/20 个 train 家族及相应比例。
- `audit_rows(partitions) -> dict` 输出覆盖、捷径、隔离和分歧统计。

- [ ] **Step 1: 写破坏性与覆盖失败测试**

```python
def test_family_has_same_final_turn_and_three_actions():
    rows = build_family("technical", 0, "train")
    assert len({final_user_text(row) for row in rows}) == 1
    assert {row["gold_action"] for row in rows} == {"retrieve", "skip", "clarify"}
    assert sum(row["counterfactual_role"] == "irrelevant_keep" for row in rows) == 1
```

另测角色/标点序列不能唯一决定标签、编号独立、直接/工具多轮覆盖、版本冲突、对象更正、草案与生效条款、部分材料、空字段、超长字段、重复 ID、家族跨分区、公开/旧压力来源混入均正确拒绝或计数。

- [ ] **Step 2: 初跑失败后实现构建器与审计器**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_thesis_v4 -v`  
Expected: 初跑 FAIL，实现后 PASS。至少六类表面句式与动作交叉；训练、验证和校准使用不同业务主题、版本链和提示词家族。

- [ ] **Step 3: 构建 v4 并执行训练前审计**

Run: `PYTHONPATH=src .venv/bin/python scripts/build_thesis_v4.py --output data-v4`  
Run: `PYTHONPATH=src .venv/bin/python scripts/audit_thesis_v4.py --data-dir data-v4 --output reports/thesis-experiments/V4-DATA/result.json`  
Expected: 只生成 train/validation/calibration；输出同末轮切换/保持矩阵、表面特征基线、家族隔离和逐类覆盖。

- [ ] **Step 4: 保存数据研究结论**

结论说明相对 v3 修复了哪些已知偏差、仍存在哪些模板与作者混杂。`annotation-review.jsonl` 初始为 `pending_human`，不得伪造人工签名；争议保留在 `disputes.json`。

---

### Task 3: 直接三分类与因子化双头的多种子公平比较

**Files:**
- Create: `scripts/run_thesis_structure_comparison.py`
- Create: `tests/test_thesis_structure_comparison.py`
- Create: `reports/thesis-experiments/V4-STRUCTURE/{protocol.json,result.json,conclusion.md,reproduce.sh}`

**Interfaces:**
- 复用 `train.main()` 和 `train_factorized.main()`；E1/E2 均使用 v4 train/validation、seed 42/17/73、相同 epochs、batch、accumulation、max_len 和学习率。
- `summarize_structure_runs(records) -> dict` 按配置汇总 NLL 均值/标准差、每类召回和家族配对区间。

- [ ] **Step 1: 写公平性失败测试**

```python
SHARED_KEYS = ("data_dir", "epochs", "batch_size", "accumulation", "max_len", "lr")

def test_e1_e2_share_budget_and_data(records):
    for seed in (42, 17, 73):
        pair = [row for row in records if row["seed"] == seed and row["experiment"] in ("E1", "E2")]
        assert len(pair) == 2
        budgets = [{key: row["training_arguments"][key] for key in SHARED_KEYS} for row in pair]
        assert budgets[0] == budgets[1]
```

另测缺 seed、重复运行、validation/test 标记错误、联合概率顺序、非有限 NLL 和输出目录复用。

- [ ] **Step 2: 初跑失败、实现计划与汇总、复跑通过**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_thesis_structure_comparison -v`  
Expected: 初跑 FAIL，实现后 PASS。

- [ ] **Step 3: 执行六次本地训练**

E1 与 E2 各运行 seeds 42/17/73，权重写入 `checkpoints/thesis-v4-e1-seed*` 和 `checkpoints/thesis-v4-e2-seed*`。每次结束立即保存元数据、验证预测、权重哈希和资源记录；失败运行也保留。

- [ ] **Step 4: 保存结构比较研究结论**

按 validation NLL 的预定规则选择后续结构，同时报告切换/保持双侧正确、retrieve 召回、skip 直接/工具分层、clarify 召回和误检索。单次优胜不得写成普遍结构优势。

---

### Task 4: 有限编码器解冻的同起点同步数配对

**Files:**
- Create: `scripts/run_thesis_unfreeze_comparison.py`
- Create: `tests/test_thesis_unfreeze_comparison.py`
- Create: `reports/thesis-experiments/V4-UNFREEZE/{protocol.json,result.json,conclusion.md,reproduce.sh}`

**Interfaces:**
- `paired_plan(source, seeds=(42,17,73), steps=900) -> list[dict]` 为每个 seed 生成 frozen/unfrozen 两臂。
- 两臂共享 Task 3 选出的直接三分类起点、数据顺序、训练预算和选择规则；unfrozen 仅解冻最后一个 encoder layer。

- [ ] **Step 1: 写配对与权重审计失败测试**

```python
def test_each_seed_has_same_source_and_budget():
    plan = paired_plan("checkpoints/thesis-v4-e1-seed42")
    for seed in (42, 17, 73):
        arms = [row for row in plan if row["seed"] == seed]
        assert len(arms) == 2
        assert len({row["source"] for row in arms}) == 1
        assert {row["max_steps"] for row in arms} == {900}
```

另测目标层 6 个 tensor 变化、其余冻结 tensor 不变、最佳快照包含解冻层、导出重载预测一致、MPS 不可用时明确失败。

- [ ] **Step 2: 初跑失败、实现、复跑通过**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_thesis_unfreeze_comparison -v`  
Expected: 初跑 FAIL，实现后 PASS。

- [ ] **Step 3: 执行六个配对训练**

每个 seed 使用 12 epochs、patience 12、max-steps 900、batch 4、accumulation 4、lr 5e-5、FP32。输出到被忽略的检查点目录，报告保存元数据、预测和哈希。

- [ ] **Step 4: 保存解冻研究结论**

按同 seed 配对报告正确数、NLL、切换/保持双侧结果、家族聚类区间、训练时间和内存。结论明确哪些收益可归于本配置末层解冻，哪些仍受单一起点和合成作者分布限制。

---

### Task 5: 虚构企业知识库与本地端到端 RAG 研究

**Files:**
- Create: `scripts/build_thesis_rag_benchmark.py`
- Create: `src/enterprise_router/local_rag.py`
- Create: `scripts/run_thesis_rag_evaluation.py`
- Create: `tests/test_thesis_rag_benchmark.py`
- Create: `tests/test_local_rag.py`
- Create: `data-thesis-rag/{documents.jsonl,evaluation.jsonl,manifest.json,annotation-review.jsonl}`
- Create: `reports/thesis-experiments/RAG-E2E/{protocol.json,result.json,conclusion.md,reproduce.sh}`

**Interfaces:**
- 文档包含 `document_id`、`domain`、`content`、`valid_from`、`valid_to`、`answer_value`、`version_chain_id`。
- 请求包含既有路由字段及 `evidence_document_ids`、`reference_answer`、`clarifying_question`、`direct_answer`、`counterfactual_role`。
- 四领域各 12 个家族，每家族 R/S/C 三条，共 144 条；另加 48 条干扰历史保持项，总计 192 条。
- `retrieve_evidence(query, documents, model, tokenizer, k=3)` 使用本地 Text2Vec；`render_answer()` 使用 `deterministic_evidence_renderer`。

- [ ] **Step 1: 写数据与执行失败测试**

```python
def test_expired_document_does_not_complete_answer():
    request = make_request(evidence_document_ids=["expired"])
    expired = make_document(document_id="expired", valid_to="2020-12-31")
    result = render_answer("retrieve", request, [expired])
    assert result["status"] == "unfinished"
    assert result["citation_supported"] is False
```

测试文件提供 `make_request(**overrides)` 和 `make_document(**overrides)` 两个最小夹具工厂，默认字段与 Task 5 接口一致。

另测空索引、top-k 越界、重复文档、错误版本、无引用、直接处理不调用检索、clarify 输出用户可补充问题、工具失败保留未完成、同表面模板覆盖三类动作。

- [ ] **Step 2: 初跑失败后实现数据、检索和生成器**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_thesis_rag_benchmark tests.test_local_rag -v`  
Expected: 初跑 FAIL，实现后 PASS。检索采用均值池化和余弦相似度；答案只从结构化证据值渲染，结果固定包含 `generator_type=deterministic_evidence_renderer`。

- [ ] **Step 3: 执行六个端到端对照**

对照为 `always_retrieve`、`always_skip`、`run3`、Task 3 结构候选、Task 4 解冻候选和 `oracle`。输出路由动作、Recall@1/3、正确文档率、正确版本率、答案正确率、引用支持率、无依据回答率、任务完成率、实际检索次数和分阶段时延。

- [ ] **Step 4: 保存 RAG 研究结论**

结论分别回答路由是否减少检索、是否保持最终答案质量、oracle 上界和主要失败类型。人工复核表保持 `pending_human`；明确本实验验证本地确定性 RAG 闭环，不宣称开放式 LLM 生成质量。

---

### Task 6: 开发集交叉拟合校准与风险—覆盖分析

**Files:**
- Create: `src/enterprise_router/thesis_calibration.py`
- Create: `scripts/run_thesis_development_calibration.py`
- Create: `tests/test_thesis_calibration.py`
- Create: `reports/thesis-experiments/DEV-CALIBRATION/{protocol.json,result.json,conclusion.md,reproduce.sh}`

**Interfaces:**
- `probability_metrics(probabilities, labels) -> dict` 返回 NLL、multiclass Brier、10-bin ECE。
- 复用 `validate_rag_development_calibration.py` 的家族折分配、温度交叉拟合和策略交叉拟合思路，不生成最终部署阈值。

- [ ] **Step 1: 写校准失败测试**

```python
def test_all_abstain_is_not_safe_success():
    rows = [{"gold_action": "retrieve", "final_action": "abstain", "unfinished": True}]
    assert final_action_metrics(rows)["unfinished_rate"]["estimate"] == 1.0
    assert final_action_metrics(rows)["retrieve_recall"]["estimate"] == 0.0
```

另测温度折、策略折和评分折家族不交叉、ECE 空箱忽略、非法概率、权重哈希不变、所有折均含三类动作。

- [ ] **Step 2: 初跑失败、实现、复跑通过**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_thesis_calibration -v`  
Expected: 初跑 FAIL，实现后 PASS。

- [ ] **Step 3: 对开发候选执行交叉拟合校准**

只读 v4 calibration，输出原始与交叉拟合温度的 NLL/Brier/ECE、风险—覆盖曲线、全 abstain 比例和逐动作门槛结果。不得打开 v3 或未来最终测试。

- [ ] **Step 4: 保存开发校准研究结论**

结论说明概率改善是否转化为实际动作改善、哪些风险门槛无法同时满足，以及为何当前阈值仍不能作为最终部署策略。

---

### Task 7: XRAG 与 AmbigQA 公开能力诊断

**Files:**
- Create: `scripts/fetch_thesis_public_sources.py`
- Create: `scripts/run_thesis_public_diagnostics.py`
- Create: `tests/test_thesis_public_diagnostics.py`
- Create: `reports/thesis-experiments/PUBLIC-DIAGNOSTICS/{protocol.json,result.json,conclusion.md,reproduce.sh}`

**Interfaces:**
- 复用 `prepare_public_counterfactual_eval.py prepare/score`。
- 使用 Hugging Face 只读 API：`/api/datasets/{dataset}/revision/main`、`/splits?dataset=...`、`/rows?dataset=...&config=...&split=...&offset=0&length=100`。
- 原始响应、README/LICENSE、40 位 commit SHA 和本地文件 SHA-256 保存到 `data-public-diagnostics/`。
- `summarize_source(stat) -> dict` 在零有效家族时返回 `status=not_evaluable` 和空比率，否则返回逐角色及整组指标。

- [ ] **Step 1: 写公开诊断失败测试**

```python
def test_zero_families_is_not_evaluable():
    summary = summarize_source({"families": 0, "families_all_correct": 0})
    assert summary["status"] == "not_evaluable"
    assert summary["all_correct_rate"] is None
```

另测非 40 位 revision、响应缺行、重复 source ID、淘汰原因计数守恒、XRAG 与 AmbigQA 不合并总分。

- [ ] **Step 2: 初跑失败、实现下载与审计、复跑通过**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_thesis_public_diagnostics -v`  
Expected: 初跑 FAIL，实现后 PASS。网络测试使用本地假响应，不访问公网。

- [ ] **Step 3: 获取固定版本并执行转换与评分**

分别获取 XRAG 中文和 AmbigQA 英文最多前 100 条源记录，记录实际返回数和许可。使用候选 tokenizer 重新打包，分别评分 run-3、结构候选和解冻候选。网络失败时保存 `status=blocked` 和错误摘要，不制造公开结果。

- [ ] **Step 4: 保存公开诊断研究结论**

按来源报告有效家族、转换淘汰、逐角色命中及整组全对率。结论写明 XRAG 衡量指定公开资料充分性、AmbigQA 衡量单解读澄清，二者不构成企业验收。

---

### Task 8: 性能复核、全量回归与阶段研究总结

**Files:**
- Create: `scripts/run_thesis_performance.py`
- Create: `scripts/audit_thesis_experiments.py`
- Create: `tests/test_thesis_performance.py`
- Create: `tests/test_thesis_experiment_audit.py`
- Create: `reports/thesis-optimization-summary.md`
- Modify: `reports/thesis-topic-analysis.md`
- Modify: `README.md`
- Modify: `progress.json`

**Interfaces:**
- `audit_experiment_tree(root) -> dict` 验证每个实验四件套、结论非空、哈希一致、无测试访问、状态一致。
- 性能测量区分加载、首次、热态 P50/P95、吞吐、路由、检索、生成、MPS allocated/driver 和 RSS。

- [ ] **Step 1: 写性能与审计失败测试**

测试空计时样本、nearest-rank P95、冷启动不得混入热态、MPS synchronize、并发分母、缺结论、空 limitation、结果哈希变化、失败实验被汇总成通过、`pending_human` 被写成已完成时均拒绝。

- [ ] **Step 2: 初跑失败、实现、复跑通过**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_thesis_performance tests.test_thesis_experiment_audit -v`  
Expected: 初跑 FAIL，实现后 PASS。

- [ ] **Step 3: 执行统一性能和标准回归**

短请求使用 v4 validation 的固定输入，候选预热后串行测量并做并发 1/4/8；RAG 使用 Task 5 数据。运行：

```bash
PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv/bin/python scripts/verify_research_development.py \
  --output reports/thesis-experiments/FINAL-REGRESSION/result.json
```

另用 `checkpoints/run-3` 启动本地服务，实际调用 `/health` 和 `/route`，保存设备、精度、冷启动和动作；研究候选单独做 CLI 冒烟。

- [ ] **Step 4: 保存性能结论和阶段研究总结**

汇总 v4 数据、结构、解冻、RAG、开发校准、公开诊断和性能结果，逐项列出观察、证据范围、未解决瓶颈和下一轮预登记建议。更新 `reports/thesis-topic-analysis.md`、README 和 `progress.json` 的真实状态，不写成最终验收完成。

- [ ] **Step 5: 审计并清理交付**

Run: `PYTHONPATH=src .venv/bin/python scripts/audit_thesis_experiments.py --root reports/thesis-experiments --output reports/thesis-experiments/audit.json`  
Run: `git status --short`  
Expected: 每次实验都有研究结论且与结果一致；删除本次运行产生且无需交付的临时日志，保留原始研究证据。最终回复列明优化结果、未通过门槛、人工复核待办和 GitHub 推送状态。
