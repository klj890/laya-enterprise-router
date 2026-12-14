# 第 27 轮　过程、复现与多段排序勘误

[研究结果](context-applicability-2026-12-12.md) · [全表](context-applicability-tables-2026-12-12.md) · [预先登记](../docs/plans/2026-12-12-context-applicability.md) · [替换对照](../docs/plans/2026-12-12-context-applicability-followup.md) · [排序勘误](../docs/plans/2026-12-12-context-applicability-erratum.md)

## 开发实验时间线

1. 2026-12-12 新加坡时间。查阅 README、已有训练结论和第 26 轮建议，核对第 24 至 26 轮输入、预测和摘要。第 24 轮 Laya MPS 原生预测作为基线。第 26 轮提供 d3 两种选项顺序的完整两问输出，直接三分类沿用第 24 轮。复算均在本地执行，未启动云端实例。未用于任何训练监督。
2. 定义 [F82–F84](../docs/plans/2026-12-12-context-applicability.md)，固定原第 11 轮的任务清理与家族边界。长输入清除 tenant、L/F 数字编号、开头的跨项连接语和全训练共有的背景行，保留其他文字。原长 370 个投影项清理后历史为空，故全部回到正文路径。由现有拆分提供任务边界，未测自动拆分。禁止在特征中传入元数据、gold、is_focus 或选项位置。监督可以使用训练分区已有标签和同一家族内的动作变化。标签重复与样本独立性分开记录。
3. [本地运行脚本](../scripts/run_context_applicability.py)核对 6 个 checkpoint 文件和运行计划摘要。宿主 MPS 可用，Apple M3 Pro，PyTorch 2.11.0，冻结 run-3 的 768 维编码器，MPS FP32。模型 SHA-256 为 `bcef88d944f676adfe4f53b1d4d570142c36887954466cd3a6bfc94d4bf880d9`。编码时按用户消息序列化，联合输入按历史、任务顺序。无截断，掩码均值和 L2 归一化用 F07。四个线性读出在 CPU FP64 计算，惩罚固定 0.001。Q 和 H 按 F09、F10 拟合，每个原请求权重相同，内部按项平分，目标为三类独热编码。T、J 用 F79 的二元解，正负总权重各一半，零分界。独立训练各个读出，未保存新权重或改动线上路径。
4. Q 来自 192 条已有覆盖训练和 930 个原长训练子项，共 1,122 行，去重后 755 种输入。H 来自 18 对及 24 组三元训练家族，108 行均不同。T 的 336 条训练投影有 72 条会因背景变化而改变动作，清理后只有 42 种任务。J 使用这 336 条联合输入及原交叉训练的 72 对相关与无关材料，共 480 行、432 种。额外交叉对来自同一批三元训练家族。各头数据有重叠，不能将数量相加当独立样本。本轮训练与开发按家族分隔，未使用开发错误做增强。
5. 批量抽取每项三种视图，单批至多 16 个序列。每个开发项保存两个三类分数和两个二元分数。只有存在背景且 T、J 都通过才用 H。两个进程各加载一次完整 checkpoint，并实际执行独立长前 8 条原生分类，逐条与旧预测核对，无截断。对比原生使用未改策略的最大分数类别，未使用线上回退规则。
6. 第一轮结束 20:06:40。观察到 G 提高整题且 d3 路径间仍有大幅差异，才加入 F85 的固定分流替换和按清理任务检查的探索分析。两次进程的主计划、原始数据、拟合方式均相同。正反序只改变 d3 的选项次序，未修改 G。F85 两个端点必须逐项还原原方案和 d3 分流。[复算程序](../scripts/audit_context_applicability.py)对齐原始索引和 ID，[替换对照](../scripts/compare_applicability_paths.py)还记录了每题被哪一路阻断。与第 11 轮 both 方案同样选中 55 项，均未选中 238 项，仅本轮选中 20 项，仅原方案选中 23 项。两种方案都使用原清理方式，但编码器与联合输入组织方式不同。
7. [重复模板分析](../scripts/audit_applicability_templates.py)只能在完成评分后运行。按完全相同的清理后任务聚合，禁止根据该结果改标、移除重复题或构造新的训练题。按家族做 10,000 次配对重采样，使用 NumPy 默认生成器种子 2701。每次取 24 个家族，每个家族保留全部 3 题，按 F84 取正确率差的 2.5% 与 97.5% 分位。没有对已知模板和反复实验进行推断修正。

## 计时与复核

|过程|[首个进程](evidence/context-applicability-2026-12-12/local.json)|[第二个进程](evidence/context-applicability-2026-12-12/repeat.json)|
|---|---:|---:|
|加载 run-3，秒|4.285|2.861|
|首次单序列编码，秒|0.650|0.187|
|训练编码与拟合，秒|13.876|13.795|
|独立长 336 项批量特征与读出，秒|9.943|10.051|
|首次独立小批执行，毫秒|90.29|92.37|
|热 P50，毫秒|41.18|41.17|
|热 P95，毫秒|68.20|69.71|
|热 P99，毫秒|71.68|74.17|

每项一次小批前向，包含任务、历史和联合三条序列，实际仍计算全部分数。5 个预热请求后在 336 个子项上各热测一次。计时含分词、编码、回传 CPU 和四头分数，不含上游拆分、清理、比较分数后选择动作或后端执行。使用逐项时间升序第 $\lceil np\rceil$ 项。不同进程的加载可能受系统缓存影响。两次 1,422 个常规子项、144 个交叉样本和 64 个多段样本的分数完全一致。独立长两次热测相对批量决策的动作、分流差异均为 0。未计量本轮显存峰值。d3 仅报告逻辑单问次数，没有跨硬件累计时延。

## 勘误与影响范围

首次报告显示按阈值可正确选齐 1 个任务，但两段必要材料得分均超过无关段的任务却为 0。用纯分数回归检查得到 0 而预期为 2。定位到[旧评估器](../scripts/validate_crossed_evidence_relevance.py)使用了两次相同的相关段掩码，现已把右侧取最大值的范围改为无关段。按 F86 严格比较，并列不算通过。[修正前](evidence/context-applicability-2026-12-12/results-before-ranking-fix.json)和[修正后](evidence/context-applicability-2026-12-12/results.json)保留对照，所有动作、分流、阈值选段、计时及 d3 比较不变。本轮 G 的严格排序由 0 更正为 5/16 个任务、2/8 道请求。按阈值准确找齐仍为 1/16、0/8。

**撤回[11 月 29 日实验报告](validation-implementation-2026-11-29.md)第 189 行关于所有方法都无法排对必要片段的判断。** 原档保留，论文引用使用下表。采用[原评估快照](evidence/crossed-evidence-relevance-development-2026-11-29.json)相同的 Text2Vec 权重、MPS FP32、CPU FP64 [重放七种方法](evidence/context-applicability-2026-12-12/november-replay.json)。逐字段核对，除两个排序计数外完全一致。第 11 轮直接用[旧分数](evidence/evidence-gate-2026-12-12/results.json)复算，[更正差异](evidence/context-applicability-2026-12-12/results.json)在 `historical_ranking_corrections` 字段。旧文件中的两项均为零。

|来源|方法|严格排序正确任务 /16|两任务同时排对 /8|
|---|---|---:|---:|
|11 月|prior_filter|10|3|
|11 月|crossed_interaction|12|4|
|11 月|crossed_joint|3|1|
|11 月|task_only|0|0|
|11 月|passage_only|4|0|
|11 月|embedding_cosine_ranking|11|3|
|11 月|literal_bigram_ranking|5|2|
|第 11 轮|task|0|0|
|第 11 轮|background|2|0|
|第 11 轮|joint|2|1|
|第 11 轮|expanded|3|1|
|第 11 轮|both|2|0|
|第 11 轮|cos_crossed、cos_relation、task_cos 各自|11|3|

11 月 crossed_interaction 排对 12/16，但按零分界准确选齐只有 2/16。排序能力不能代替绝对分数判断。更正后旧版本在上述两项与当前程序输出不同。保留历史摘要与新清单，勿用旧结果做这两项的精确回放目标。

## 离线复现

在项目根目录运行。先验证已有记录，命令不创建云端资源。结果、替换表、重复模板、分项表和公式已逐字节重建。开发测试初次通过 437 项，排序修复后通过 438 项，最后加入历史差异范围检查后发现 466 项，排除 27 项直接访问封存分区的测试，[439 项通过](evidence/context-applicability-2026-12-12/checks.json)，文件审计拦截为空。未编译论文版面。

```bash
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
p=.venv/bin/python
h=reports/evidence/context-applicability-2026-12-12
set -e
out=$(mktemp -d)
$p scripts/audit_context_applicability.py "$h" "$out/results.json"
$p scripts/compare_applicability_paths.py "$h" "$out/paths.json"
$p scripts/audit_applicability_templates.py "$h" "$out/templates.json"
$p scripts/tabulate_context_applicability.py "$h" "$out/tables.md"
$p scripts/export_applicability_equations.py "$out/equations.tex"
for n in results paths templates; do cmp "$h/$n.json" "$out/$n.json"; done
cmp reports/context-applicability-tables-2026-12-12.md "$out/tables.md"
cmp reports/mathematical-methods-r27.tex "$out/equations.tex"
echo identical
$p scripts/verify_research_development.py --output "$out/checks.json"
```

重新拟合需要宿主 MPS 和本地 run-3。上面创建的临时目录可作为新输出，两个进程按顺序启动。相关历史勘误的重放需原本地缓存，无需云端。

```bash
$p scripts/run_context_applicability.py "$out/local.json"
$p scripts/run_context_applicability.py "$out/repeat.json"
$p scripts/audit_context_applicability.py "$out" "$out/new-results.json"
$p scripts/validate_crossed_evidence_relevance.py --device mps \
  --model "$HOME/.cache/huggingface/hub/models--shibing624--text2vec-base-chinese/snapshots/183bb99aa7af74355fb58d16edf8c13ae7c5433e" \
  --output "$out/november-replay.json"
```
