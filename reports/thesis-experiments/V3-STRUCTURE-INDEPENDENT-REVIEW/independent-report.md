# Strengths

1. **V2 的跨分区结构同构 P0 已实质修复。**  
   `src/enterprise_router/dataset_v4.py:58-85,96-142` 为不同 split 使用独立 history wording、challenge/final-template 偏移和 keep 轮换；`dataset_v4.py:226-230,263-266` 在屏蔽主题及对象 ID 后拒绝跨 split canonical 重复。  
   `tests/test_thesis_v4.py:51-67` 的负对照不是恒真检查：替换主题和对象 ID 的克隆会被拒绝。已保存的独立执行证据进一步报告 2,240 行中跨 split canonical 重复为 0（`V3-DATA-INDEPENDENT-VERIFICATION/result.json:7-16`）。

2. **keep 的末轮模板不再唯一决定标签。**  
   keep 动作来自三项变体轮换（`dataset_v4.py:126-141`），而非 final template。独立报告核验 18/18 个 split×模板组合均含三种动作。  
   split 内 challenge 与 final template 仍一一对应，但这是调用方已披露的 P2 多样性限制；当前证据不支持把它升级为跨分区克隆或唯一标签捷径。

3. **V3 结构结果、选择和结论一致。**  
   `V4-STRUCTURE-V3/result.json:11-13,498-500,980-1001` 与调用方数值一致：
   - E1：accuracy `0.44375`，NLL `1.1342274745`
   - E2：accuracy `0.5229166667`，NLL `1.0202518106`
   - E2−E1：`+0.0791667`，区间 `[0.0197917, 0.1354167]`
   - E2 为结构候选，E1 seed73 为最低 NLL 解冻起点  
   `conclusion.md:5-13` 和主汇总 `reports/thesis-optimization-summary.md:19` 均与之相符，没有写成普遍结构优势。

4. **factorized_action 的完整动作路径已进入计时边界。**  
   `scripts/run_thesis_performance.py:94-97,113-122` 在同一次计时调用中执行 `encode_rows`、双头 logits、联合概率、argmax、`LABELS` 映射及设备同步；不再只测部分头部计算。

5. **checkpoint replay 根目录已隔离。**  
   `src/enterprise_router/thesis_evidence.py:58-64` 生成独立 replay 根；结构和解冻复现命令分别传入该根目录（`run_thesis_structure_comparison.py:317-320`、`run_thesis_unfreeze_comparison.py:264-267`）。  
   当前 V3 命令使用 `checkpoints/v4-structure-v3-REPLAY`，不会覆盖原始 checkpoint；V4 数据 replay 也同时更换数据与证据输出路径。

6. **其余 Review Focus 的实现均存在，且历史分表有效。**
   - 全 abstain：`src/enterprise_router/protocol.py:122-151` 保留完整分母并把 abstain 计为未完成；对应测试见 `tests/test_thesis_calibration.py:20-23`。
   - 空检索、失效/错误证据、工具失败：`src/enterprise_router/local_rag.py:5-16,58-82` 均保持未完成或无检索调用。
   - 公开诊断零家族：`scripts/run_thesis_public_diagnostics.py:24-33` 返回 `not_evaluable`，并保留转换淘汰信息。
   - 确定性生成器：`local_rag.py:39-49` 和 RAG `result.json` 均记录 `generator_type=deterministic_evidence_renderer`。
   - 主汇总把 V4 V1/V2、旧解冻、旧 RAG 和旧性能结果放入“缺陷历史与替代结果”，V3 数据/结构位于当前证据表。

7. **主回归原始记录已找到并核对。**  
   `reports/thesis-experiments/.structural-v3-regression.json:34-56` 确实记录 `ran=689`、`passed=686`、3 skipped、无 failures/errors、`blocked_file_accesses=[]`。同名旧 `.final-regression-v3.json` 是 681 项历史输出，不应与本次 structural-v3 记录混淆。

# Declined to judge

- 本轮仅做**静态代码检查和已保存执行证据核验**；没有重新运行测试、训练、checkpoint tensor 重载或会写目录的 reproduce 脚本。
- `V4-UNFREEZE-V3` 仍在运行，因此不判断其配对收益、目标 tensor 变化或重载一致性。
- structural-v3 的公开诊断、校准、RAG 和性能尚未重跑；旧 RAG/公开结果只用于检查代码与历史分类，**不作为 V3 模型效果证据**。
- 560 个家族仍为 `pending_human`；不判断人工语义质量、真实企业外部有效性或生产适用性。
- 空 guard 日志仅表示没有记录到被阻止的访问尝试，不被解释为对所有历史文件访问的独立证明。

# Critical

无。未发现仍需阻断 structural-v3 数据/结构阶段的新 P0。

# Important

### I1 — Guard 对相对路径的解析仍可能绕过实际外部保留路径  
**位置：** `src/enterprise_router/thesis_evidence.py:24-30,44-52`  
**类型：静态确认；未主张当前训练曾利用该路径。**

`_normalized_path()` 把所有相对路径固定拼到仓库 `ROOT`，而不是按进程当前工作目录解析；`os.open` hook 也只读取 `arguments[0]`，没有处理 `dir_fd`。因此：

- 进程进入外部 `data-public-diagnostics-v2` 后，`open("xrag.jsonl")` 会按仓库内路径判断；
- `os.open("xrag.jsonl", ..., dir_fd=<外部保留目录 fd>)` 同样只检查文件名。

这两种实际目标路径都可能绕过保留输入检查。现有测试只覆盖绝对外部路径和普通仓库相对路径，未覆盖上述情况。

**影响：** 标准运行目录和已测绝对路径场景正常，但 guard 尚不能作为完整的进程级访问边界。  
**修复建议：** 相对路径按实际 cwd 解析；对 `os.open` 结合 `dir_fd` 求真实目标并复查，无法安全解析时在受保护入口中 fail closed。增加外部目录 `chdir` 和 `dir_fd` 两个子进程负对照，同时保留正常开发文件对照。

### I2 — 实验完整性审计没有完整执行其声明的结论/manifest 合同  
**位置：** `scripts/audit_thesis_experiments.py:31-39`  
**类型：静态确认；当前抽查的 V3 四件套本身非空且 manifest 完整。**

存在两个缺口：

- `:31-34` 只检查四个 Markdown 标题是否存在，不检查标题后的内容是否非空，因此空 limitation 也能通过；
- `:35-39` 只验证 manifest 中已列出的哈希，不要求 `protocol.json`、`result.json`、`conclusion.md`、`reproduce.sh` 四项都必须出现在 `sha256` 中。

这与计划 Task 8 的“结论非空、哈希一致”及空 limitation 拒绝要求不完全一致，现有 `tests/test_thesis_experiment_audit.py` 也未覆盖这两种负例。

**影响：** “integrity passed” 不能完整证明上述两项合同，可能给损坏或删减后的证据包误发通过结果。  
**修复建议：** 逐段提取并 `.strip()` 验证四个结论部分；要求 manifest 的哈希键集合精确覆盖四个必需工件，并添加空段落、缺 manifest 键及额外未知键测试。

# Minor

### M1 — 前三种 counterfactual role 的“表面基线”是恒为 1 的退化指标  
**位置：** `src/enterprise_router/dataset_v4.py:300-309`；结果体现于 `V4-DATA-V3/result.json:91-106`

代码先按 role 切分，再在该子集内预测 `gold_action`。`history_retrieve`、`history_skip`、`history_clarify` 每个子集都只有单一标签，所以多数类基线天然为 `1.0`，与 surface signature 是否携带额外信息无关。

**影响：** 不影响全局及 keep 捷径结论，但这三项数值不能解释为有效的表面基线比较。  
**修复建议：** 移除或标记为 `not_evaluable`；若需比较模板增量信息，应在含多标签的相同评分集合上比较 majority、surface-only 和加入 surface 后的结果。

# Assessment

**修复后可合并。**

指定的 structural-v3 核心修复——canonical 克隆识别、keep 唯一标签捷径、V3 结论一致性、完整因子化计时、checkpoint replay 隔离及历史分表——均通过本次静态与证据核验；旧跨分区结构同构 P0 不再成立。

合入前建议修复两个 Important：guard 的相对路径/`dir_fd` 残余绕过，以及实验审计合同缺口。它们不否定已保存的 V3 数据与结构数值，但会影响后续实验的访问边界和证据完整性保证。解冻及下游 V3 实验仍按进行中等候，不作为本次缺陷或最终验收结论。