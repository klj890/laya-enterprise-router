# Candidate outcome pilot seed v1 准备报告

日期：2026-09-29  
状态：数据就绪；执行未就绪；训练未就绪

## 结果

新增独立的 `pilot-seed-v1`，用于先验证真实候选推理、严格评分和候选互补性，再决定是否扩展到原计划的 300 请求。原 `pilot-local-v1` 的 303 条审查草案保持不变，没有将其待审记录或 5 条 smoke 输出混入正式 outcome。

种子包含 60 条 AI 编写的合成任务、15 个模板 family，每个 family 4 条且完整位于单一分区：

| 项目 | 数量 |
|---|---:|
| train | 48 |
| validation | 12 |
| self-contained | 20 |
| fixture-backed | 20 |
| clarification-expected | 20 |
| 可见 AI 合成 fixture | 20 |
| 私有 rubric / verifier | 60 / 60 |
| outcome | 0 |

validation 中三种 lane 各 4 条。该集合只用于确定性 seed 预实验，不是独立测试、人工专家标注、真实企业数据或业务验收集。

## 冻结与防泄漏

- 请求只包含模型可见的任务和 fixture；expected answer 只位于私有 rubric/verifier sidecar。
- 使用专用 `pilot-request.schema.json`，避免与历史 request-only pool 的 schema 混用。
- manifest 绑定 5 个数据文件、5 个 schema、协议源码和 verifier 源码的 SHA256。
- `audit_frozen_seed` 会拒绝文件增删、symlink、数据 hash 漂移、源码/schema 漂移、重复 sidecar ID、family/conversation 跨分区以及“篡改内容后重算 manifest hash”。
- 生成器从内存中的版本化模板生成，不读取 train/validation/calibration/test/challenge 或 mixed provenance 文件。
- verifier 严格解析单一 JSON 对象；重复 key、额外字段、类型混淆、错误答案、拒答、非有限值、格式错误和截断均失败，未知 verifier 返回 `needs_review`。

## 输出与复现

- 冻结目录：`data/candidate-router-v1/pilot-seed-v1/`
- manifest：`data/candidate-router-v1/pilot-seed-v1/manifest.json`
- 生成/审计：`src/enterprise_router/pilot_protocol.py`
- verifier：`src/enterprise_router/pilot_verifiers.py`
- CLI：`scripts/prepare_frozen_candidate_pilot.py`

推荐 seed 输出上限为 128 token；后续标准 lane 暂定 256 token。此前 smoke 的 64-token 上限导致 3/5 输出截断，不再作为正式上限沿用。

## 验证

- 当前冻结目录调用 `audit_frozen_seed` 通过。
- 完整仓库 unittest：110/110 通过。
- `compileall` 和 `git diff --check` 通过。
- 测试过程没有调用 GPU、网络或付费 LLM API。
- 完整旧回归测试会按其既有职责审计历史 held-out 数据；这与新 seed 生成路径的零输入分区读取边界分开报告。

独立验证先发现并促成修复了三个 P2：专用 request schema 缺失、重复 rubric/verifier 可被字典覆盖、conversation 可跨分区。修复后重新生成 manifest 并复验通过。

## 剩余门禁

`data_ready=true` 不等于可执行或可训练。当前仍保持：

- `execution_ready=false`：尚未冻结下一轮候选 revision、运行参数、实际时租和 GPU 时长预算；
- `training_ready=false`：尚无真实 candidate outcome，不能训练候选条件化路由器；
- `outcome_count=0`：原 5 条 smoke 是运行证据，不属于本种子正式 outcome。

下一次开启 GPU 前应先完成 60×候选数的槽位预算和停止条件冻结。建议先只执行已缓存的 L0 Qwen3.5-4B 共 60 条，验证评分覆盖与任务难度；若所有任务被单一小模型轻易支配，则应增加有区分度任务，而不是直接下载更大模型或扩到 300 条。
