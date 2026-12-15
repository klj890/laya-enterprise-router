# 独立核验结论

**通过 V3 最终开发证据核验，无 P0/P1；有 2 项 P2，不影响本次已保存指标、完整性和证据边界结论。**

本次只读检查覆盖了指定的 19 个目标实验目录、汇总文档和 `progress.json`。未读取保留测试数据，未启动训练或 MPS 任务，未修改工作树文件；仅按要求在 `/tmp` 写出审计结果。

## 1. 实际运行的轻量命令

### JSON 语法与 progress 内容

```bash
python -m json.tool progress.json
```

通过。`v4_optimization_v3` 的关键数字、候选 checkpoint、封存状态和人工复核状态均与实验结果一致。

### 严格实验完整性审计

```bash
PYTHONPATH=src .venv/bin/python scripts/audit_thesis_experiments.py \
  --root reports/thesis-experiments \
  --output /tmp/laya-v3-final-audit.json
```

结果：

```json
{"output": "/tmp/laya-v3-final-audit.json", "experiment_count": 77}
```

审计文件中 **77/77 目录均为 `status=completed`、`integrity=passed`**。

### 聚焦单元测试

```bash
PYTHONPATH=src .venv/bin/python -m unittest \
  tests.test_thesis_performance \
  tests.test_thesis_experiment_audit \
  tests.test_thesis_summary -v
```

结果：

```text
Ran 16 tests in 0.702s
OK
```

即 **16/16 通过，0 失败、0 错误**。

此外，使用只读内联 Python 从预测明细、RAG runs、公开诊断标签和原始回归 JSON 独立复算；最终断言全部通过。

## 2. 指标独立复算

### 结构比较：6 个 run、1,920 条预测

从每个 run 的 320 条 `predicted_action/gold_action` 重算：

| 指标 | 独立复算 |
|---|---:|
| E1 平均准确率 | **0.4437500000** |
| E2 平均准确率 | **0.5229166667** |
| E2−E1 | **0.0791666667** |
| 95% family bootstrap 区间 | **[0.0197916667, 0.1354166667]** |

三种子结果也逐项一致：

- E1：0.434375、0.440625、0.45625
- E2：0.525、0.51875、0.525

使用 80 个 scenario family、10,000 次有放回家族抽样独立复算，区间与保存结果一致。

### 解冻比较：6 个 run、1,920 条预测

| 指标 | 独立复算 |
|---|---:|
| frozen 平均准确率 | **0.4791666667** |
| unfrozen 平均准确率 | **0.565625** |
| unfrozen−frozen | **0.0864583333** |
| 95% family bootstrap 区间 | **[0.04375, 0.1270833333]** |
| 平均 NLL delta | **+0.1210820278** |

准确率提升与 NLL 变差的并存关系记录正确，没有把动作收益误述为概率质量改善。

### RAG：6 臂、1,152 条运行记录

从各臂 192 行预测重新累计答案正确数和 `rag_dispatch_count`：

| 臂 | answer correct | 实际 RAG calls |
|---|---:|---:|
| unfreeze | **0.4166666667（80/192）** | **81** |
| structure | **0.3697916667（71/192）** | **106** |
| oracle | **0.65625（126/192）** | **64** |
| run3 | 0.1458333333 | 155 |
| always_retrieve | 0.0104166667 | 192 |
| always_skip | 0.3125 | **0** |

`always_skip` 的所有明细均为零调用，检索 P95 为 **`null`**，没有伪造零检索时延样本。

### 12 臂开发校准

逐臂读取 `cross_fitted_scaled_thresholds.gate_results` 重数失败门槛：

- **10 臂：4 项失败**
- `DEV-CALIBRATION-UNFROZEN-SEED17-V3`：**5 项**
- `DEV-CALIBRATION-UNFROZEN-SEED42-V3`：**6 项**

全部满足所述 **4–6 项**。12 臂均为：

- 320 条 calibration、4 折；
- 温度后 NLL 低于 raw NLL；
- `development_only`；
- `final_deployment_policy=false`；
- checkpoint 前后身份一致；
- 未使用测试。

结论中的 NLL、ECE、correct、abstain 和失败门槛数均与各自 `result.json` 一致。

### 公开诊断

从 prepared 标签的 `accepted_raw_actions` 与预测重新计算：

- **E2 seed42**：original 4/45、disambiguated 35/45，整组全对 **1/45**。
- **unfrozen seed17**：original 8/45、disambiguated 36/45，整组全对 **5/45**。
- 两者 XRAG 有效家族均为 **0**，保持 `not_evaluable`，未混入总分。

### 性能

保存值换算为：

```text
E1 = 53.0540000036 ms  → 53.05 ms
E2 = 64.8704170017 ms  → 64.87 ms
```

E2 测量实现覆盖：

```text
encode_rows → raw_factorized_logits → factorized_probabilities
→ 三路 argmax → LABELS 映射 → MPS synchronize
```

因此不是只计编码器或单个子头的时间。每模型保存 16 个 warm 样本的聚合结果，并发 1/4/8 分开报告。

**边界：**目录未保存逐个 warm 样本时长，因此本次只能核验毫秒换算、测量代码、RAG 链接及测试，不能从原始样本重新计算 P95。

## 3. 回归、四件套、结论与复现

- `FINAL-REGRESSION-V3.result.raw_result` 与原始文件  
  `reports/thesis-experiments/.structural-v3-final-regression.json` **完全相等**。
- 计数关系独立成立：

```text
721 discovered − 27 excluded reserved-split tests = 694 ran
694 = 691 passed + 3 skipped
failures=[] errors=[] blocked_file_accesses=[]
```

- 19/19 目标目录均具有 `protocol.json`、`result.json`、`conclusion.md`、`reproduce.sh` 和 `manifest.json`。
- manifest 恰好覆盖四个必需工件，所有 SHA-256 匹配。
- 19/19 结论的四个必需章节齐全，结论数字与 result 一致。
- 18/19 reproduce 指向完整的 `*-REPLAY` 实验输出；结构和解冻使用不同 checkpoint replay 根目录。
- 当前证据表共 30 项，只包含 V3、独立验证及明确有效基线；被替代模型结果均位于“缺陷历史与替代结果”。
- README 顶部、第 22 节和 `progress.json` 的主要数值与实验证据一致。

## 4. 缺陷分级

### P0

**无。**

### P1

**无。**

### P2

1. **第 22.2 节有过渡状态残留。**  
   `reports/thesis-topic-analysis.md:417` 仍写“三组……冻结/末层解冻配对正在运行”，但第 419 行及 `V4-UNFREEZE-V3` 已明确全部完成。属于文档时态不一致，不影响实验数值。

2. **FINAL-REGRESSION-V3 的 reproduce 只重放原始回归 JSON。**  
   它生成 `.structural-v3-final-regression-REPLAY.json`，不会像其他 18 个实验一样重建完整 `FINAL-REGRESSION-V3-REPLAY` 四件套。现有原始结果、包装结果和 manifest 均一致，因此不是证据伪造或覆盖问题，但完整复现封装不足。

## 最终判断与明确限制

**V3 最终开发证据链核验通过：数值可回溯、目标目录完整性通过、结论与结果一致、旧缺陷结果未被当作当前证据。**

但这仅表示开发研究证据成立，**不表示模型通过最终校准、独立保留测试、人工语义验收或生产准入**。主要限制仍是：

- 全部 2,240 条数据仍为 `pending_human`；
- 短测试继续封存，本次未读取；
- 公开 XRAG 不可评估，AmbigQA 整组表现较弱；
- 所有校准臂仍有风险门槛失败；
- RAG 检索召回和确定性渲染不能代表开放生成质量；
- 性能是小样本、同机 MPS FP32 比较；
- 本次未重跑完整 694 项回归，也未执行任何 MPS reproduce。