# 第 31–35 轮复现实验与审计记录

2026-12-12，Asia/Singapore。依据[总方案](../docs/plans/2026-12-12-accuracy-latency.md)、[执行登记](../docs/plans/r31-r35-execution.md)、[训练补登](../docs/plans/r32-fit-addendum.md)、[揭分前登记](../docs/plans/r35-lock.md)。新增[公式 F99–F109](mathematical-methods-r31-r35.tex)可接在[前 30 轮公式](mathematical-methods-r30.tex)后。F99–100 复判上限及捷径，F101 相似度与折外选择，F102–104 表示、标准化、条件损失与硬覆盖，F105 速度，F106 校准，F107 家族配对。未安装 XeLaTeX，只核查文本、编号和环境配对。

## 先核对已有记录

从项目根目录使用项目环境，不准用新确认结果回选本轮。下列生成器检查输出到独立临时目录，不修改冻结语料。旧训练 hash、锁定的依赖、逐行判断和性能记录由[审计程序](../scripts/audit_accuracy_latency.py)复核。原始公开语料和研究权重未发布，完整重算需要本机对应缓存。重复计时本身会变化。

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
p=.venv/bin/python
tmp=$(mktemp -d)
$p scripts/r32_training.py --pilot --output "$tmp/pilot.jsonl"
$p scripts/r32_training.py --output "$tmp/requests.jsonl"
cmp "$tmp/pilot.jsonl" reports/evidence/r32-training/pilot.jsonl
cmp "$tmp/requests.jsonl" reports/evidence/r32-training/requests.jsonl
$p scripts/r32_validation.py --check
$p scripts/verify_research_development.py --output "$tmp/checks.json"
```

## 从头复现时的边界

以下记录实际执行顺序及等价命令。应在独立研究副本运行，预先保留历史证据、配置和 run-3。仅在新的输出目录执行生成步骤，不覆盖本次记录。新副本需先创建 `reports/evidence` 下 r31-coverage、r32-training、r32-controls、r33-models、r34-timing 和 r35-confirmation 目录与 `checkpoints/r33-research`。验证作者生成器使用独立路径 r32-validation。原始开发归档有哈希依赖，不应改变旧文件。各次复现重新生成自身的时间戳与锁文件。

1. 宿主机确认 MPS 可用并实际创建张量。默认 run-3 未更换。运行 `$p scripts/r31_coverage.py` 得到 [R31 清单](evidence/r31-coverage/inventory.json)。自动导入旧训练和开发装配函数，固定模板清洗和分区。没有启用 v3 正式训练、校准或盲测。
2. 先训练侧试采，审计后独立冻结验证和完整训练。初次试采核查使用 `r31_coverage.coverage` 和实际 run-3 tokenizer 双视图 token 计数；首版存 [pilot.json](evidence/r32-controls/pilot.json)。确认通过后更正三条请求。复现时用上面两条训练生成命令指定新副本路径，验证侧 `$p scripts/r32_validation.py --freeze`，随后 `$p scripts/r32_quality.py`。这一步只输出统计，不给拟合器任何验证标签。
3. [外部开发成员](r32-public.md)使用下列固定地址。程序先验证压缩包和成员哈希，只取指定 dev，不展开其他成员。原文及转换结果放在本机临时目录。RiSAWOZ 许可与作者、ShARC 来源与相同许可条件见来源表，转换结果仅本地研究用。

```bash
curl -fsSL https://sharc-data.github.io/data/sharc1-official.zip -o /private/tmp/r32-sharc.zip
curl -fsSL https://raw.githubusercontent.com/terryqj0107/RiSAWOZ/1e2d3be2b25a0540519db1664a172d85ddd62b29/RiSAWOZ-data/task5-data-Unified-generative-ellipsis-and-coreference-resolution.zip -o /private/tmp/r32-risa.zip
$p scripts/r32_public.py
```

4. 在宿主 MPS 顺序运行 `$p scripts/r32_vectors.py old`、`$p scripts/r32_vectors.py dev` 和 `$p scripts/r32_vectors.py new`。旧训练与旧开发可以预编码，新训练必须先完成数据审计。对相同输入去重，按长度排序，批 16，256 序列一组记录内存。向量放于本地忽略目录，清单记录文件与行摘要。W 用第 29 轮保留的 `heads.json`，复制为 `checkpoints/r33-research/W.json`，SHA-256 必须等于 [R29 的 heads 字段](evidence/weight-language-2026-12-12/fit.json)。缓存不存在时可在独立空临时目录通过 `$p scripts/fit_weight_language.py "$tmp/refit.json" "$tmp"` 重建，先校验摘要。
5. W 只依赖旧材料，其调度先行，未和拟合、其他计时重叠。每个命令独立进程，按顺序运行。每个阶段如发生错误先停止，勿将半组结果合并。读出只训练 CPU FP32；首次修复维度错误后从头运行。

```bash
for spec in eager:0 lazy:0 hybrid:0 lazy:1 hybrid:1 eager:1 hybrid:2 eager:2 lazy:2
do
  $p scripts/r34_benchmark.py dev "${spec%:*}" "${spec#*:}" || exit 1
done
$p scripts/r34_summary.py W
$p scripts/r33_study.py controls
$p scripts/r33_study.py models
```

6. 首次旧面板由 `r35_evaluate.py dev` 记录 [predictions.json](evidence/r33-models/predictions.json) 和 [development.json](evidence/r33-models/development.json)。后来加入已登记的三种规模读出。现行版本一次生成包含原对照的扩展表，若原记录存在，强制核对原动作一致。额外三种规模不参加选择。原输出与扩展输出均保留。实测 M0 时每进程先读取已选定权重，不因运行时间重新训练。

```bash
for spec in double:0 reuse:0 bucket:0 route:0 reuse:1 bucket:1 route:1 double:1 bucket:2 route:2 double:2 reuse:2
do
  $p scripts/r34_benchmark.py dev "${spec%:*}" "${spec#*:}" || exit 1
done
$p scripts/r34_summary.py M
$p scripts/r35_transfer.py
$p scripts/r35_evaluate.py dev
$p scripts/r35_lock.py
```

7. [锁文件](evidence/r35-confirmation/lock.json)绑定配置、代码、模型、验证数据和 P1 复判判定。新确认集与公开代理共用一次批量预测。披露前另做 6 遍逐请求计时，仅新确认集参与速度评估。每一遍只保存动作、输入对齐和耗时，不据此选择模型。确认样本的三次运行是计时重复，不能增加独立样本量。

```bash
$p scripts/r35_evaluate.py predict
for spec in reuse:0 route:0 route:1 reuse:1 reuse:2 route:2
do
  $p scripts/r34_benchmark.py validation "${spec%:*}" "${spec#*:}" || exit 1
done
$p scripts/r34_summary.py final
$p scripts/r35_evaluate.py reveal
$p scripts/audit_accuracy_latency.py
```

## 解释范围

- 数据均为合成或公开代理，不包含真实客户记录。AI 作者隔离、结构和去重规则不等同于两位人类专家的独立复核，尚无人工一致性、真实检索命中率和工具执行率。
- 数据中“内容有值”和“值在本次查询有效”需要拆开。辅助头仅在适用且有标签的位置计算 BCE，用户缺口任务与主动作高度重合。用于分析的家族、焦点、版本、正确证据、标签与理由不进编码器。
- 本阶段冻结研究读出独立保存在 `checkpoints/r33-research`，不改变导出模型 schema、默认策略和服务。没有使用付费接口、Google Cloud 或额外服务器。MPS 驱动采样与进程 RSS 无法替代 8/12 GiB 消费级独显实测。

## 重建与静态检查附注

试采、完整训练均在临时目录重建并逐字节比较，验证生成器 `--check` 比较原文与清单。两份封存的生成器有四条 Ruff 提示。训练第 853、925 行为没有占位符的 f 字符串；验证第 1367 行引用 topic、lines，只有已经处理过头部且 domain 非空才执行该分支，前一轮已赋值。将两份源文件复制到临时目录，在副本去掉两个冗余前缀，并在 family_blocks 起始初始化 topic、lines。副本检查通过，训练、验证 JSONL 与原版逐字节一致。生成器本身受 [R35 哈希锁](evidence/r35-confirmation/lock.json)约束，未改写历史源文件。其他新增审计、建模、计时、评分和测试文件通过 Ruff。

## 揭分后补充，不改主实验锁

第一项为 12 个同问题家族的六历史诊断。作者只收到追加任务定义，未看预测结果。预先与所有历史面板及两套新增数据查重。汇总以有效背景为参照。第二项为本机 Apple GPU 的精度敏感性，只读旧开发投影，读取内存中的 FP16 副本，磁盘上的 run-3 保持不变。另对两层读出矩阵逐输出行有符号 8 位舍入、反量化后再以 CPU FP32 计算，未使用 INT8 内核。F108 和 F109 是揭分后的描述性公式。

```bash
$p scripts/paired_history_supplement.py --check
$p scripts/verify_history_supplement.py
$p scripts/audit_precision_followup.py rounding
for rep in 0 1 2
do
  $p scripts/audit_precision_followup.py "$rep" || exit 1
done
```
