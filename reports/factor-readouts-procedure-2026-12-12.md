# 第 28 轮　实验过程和复现

[研究结论](factor-readouts-2026-12-12.md) · [全部表格](factor-readouts-tables-2026-12-12.md) · [原始证据](evidence/factor-readouts-2026-12-12) · [F87–F89](../docs/plans/2026-12-12-factor-readouts.md) · [事后 F90](../docs/plans/2026-12-12-factor-readouts-followup.md)

## 过程和数据

2026-12-12，新加坡时间，原记录使用 UTC。工作区包含第 25–27 轮未提交实验，沿用原始清单校验。原生模型为本地 checkpoints/run-3，权重 SHA-256 为 `bcef88d944f676adfe4f53b1d4d570142c36887954466cd3a6bfc94d4bf880d9`。主方案在本轮性能测量和拟合前写入。此前开发错误和分数已知，全部工作属于探索性研究。未新建训练题、改标签、读取保留分区、改写默认权重或启用自动跳过。没有云端运行。

1. 宿主机为 Apple M3 Pro，macOS 27.2.1，项目虚拟环境，Torch 2.11.0，确认 MPS 可用。采用两条 CPU 线程，冻结编码器在 MPS 上以 FP32 运行，掩码均值加 L2 归一化取 768 维，CPU FP64 拟合岭回归，固定惩罚 0.001。沿用 F07、F09、F10、F79、F82 和第 27 轮的 G。输入超编码上限会终止。原生调用走原始 schema，未走线上回退。原三类顺序为 retrieve、skip、clarify。
2. 20:25:48 启动[原生第一遍](evidence/factor-readouts-2026-12-12/native-0.json)。随后核对第 27 轮清单、原训练输入及 6 个面板摘要。20:28:21 [本地拟合与计分](evidence/factor-readouts-2026-12-12/local.json)结束，保留全部视图的分数。第 27 轮原生动作和 Q_H 分别逐项匹配 1,422 行，未重新选择阈值。
3. [拟合脚本](../scripts/run_factor_readouts.py)在 192 行覆盖训练上留出每类一种完整表达，共六折。每折留出 4 个家族各 8 项，拟合用另外 160 项和原长训练 930 项；留出方与拟合方的模板编号互斥。最终评分用完整 1,122 项训练。清理时去掉任务编号、租户和部分连接词，Raw 使用原任务字段，分流仍只看清理后的视图。Raw 在独立长有 231 项输入变化。清理后的 Q 按原请求等权，Center 将全部 27 个表达模板各压成一条平均特征并等权。P 按 F87 在同一组中心上依次判断澄清和检索，训练用原动作作代理，无法区分所有缺参类型。
4. H 和 Joint 均只用 18 对及 24 组三元训练家族的 108 行。前者仅编码历史，后者把历史和任务按两条用户消息序列化。C 和 N 的旧训练合计 96 行，其中 72 行对象明确。CN 用原动作训练，B 用独立的明确性目标训练，材料 S 在 88 行有定义，其中 48 行充分。N 的 8 条未选没有对应的对象，S 不读取其真值。C 的未选仍有独立给定的材料标注。V 单独使用原 N 训练中 16 句有效和 8 句过期规则，在另外 8 个 N 家族的 24 句上判断有效性。V 不参与动作融合。所有目标只在拟合或评价时读取。B、S 读完整联合输入，不提供候选清单、选择段位置、焦点标记或规则真假字段。
5. 按第 27 轮 T 与 J 均非负且有背景才能使用背景动作。短、原长、绑定、自由对话、独立长和附加直接任务分别有 49、0、196、9、75、4 项通过。原长背景在既有清理后全部为空。另在 C、N 开发部分强制读背景，不把诊断成绩并入 6 个主面板。对 24 个独立长家族按第 27 轮方式重采样 10,000 次，种子 2701，每次保留抽中家族全部 3 道题。由于多个家族共用表达，区间只能描述当前样本构成下的波动。
6. 预先指定 4 种正文与 4 种背景的交叉，主方法固定为 P_BS。看到质量结果后记录 F90，追加 Center_Joint 性能与重复句式分组。原第 27 轮逐任务表定位出现 33 次的清单与翻译句式，仅在[评分程序](../scripts/audit_factor_readouts.py)中分组，不据此决定路径或增删样本。保留全部题目。
7. 第一次拟合时模型加载 2.651 秒，单序列首次编码 0.320 秒，正文清理和原字段训练编码各 5.931、7.124 秒，六折拟合加评分 0.234 秒，完整正文读出拟合 0.035 秒，基线历史和分流拟合含编码 7.803 秒，新增背景和有效性拟合含编码 2.766 秒。批量开发分数为单次拟合，性能用新进程读取临时读出。追加组合重新拟合 Center、Joint，沿用同一 T、J。拟合期和性能期分开。第 27 轮与第 28 轮主方法额外线性系数含偏置分别为 6,152、4,614 个 FP64 值，原编码器和原生头仍一并加载。临时头不作为发布检查点。

## 性能对照

使用[主计时脚本](../scripts/time_factor_readouts.py)和[追加计时脚本](../scripts/time_factor_followup.py)。每次一个新进程，设备上没有同时跑另一个实验。原生、r27、r28 按此顺序及其倒序各测一次，追加 center 两遍在主比较之后。基础和追加的系数由原训练读出在零向量及标准基上提取，核对训练分数误差不超过 $10^{-10}$。每次加载后首个请求是同一条 2 项题。加载包含读取 schema 或临时头文件，排除启动解释器、导入模块、预先校验、投影和分词前的文本清理。两条研究路径缓存的是模型参数，未缓存子任务表示或预测。

|方法|第一遍|第二遍|
|---|---|---|
|run-3|[20:25:48](evidence/factor-readouts-2026-12-12/native-0.json)|[20:30:08](evidence/factor-readouts-2026-12-12/native-1.json)|
|第 27 轮|[20:28:29](evidence/factor-readouts-2026-12-12/r27-0.json)|[20:29:49](evidence/factor-readouts-2026-12-12/r27-1.json)|
|主方案|[20:29:04](evidence/factor-readouts-2026-12-12/r28-0.json)|[20:29:33](evidence/factor-readouts-2026-12-12/r28-1.json)|
|追加组合|[20:30:53](evidence/factor-readouts-2026-12-12/center-0.json)|[20:31:21](evidence/factor-readouts-2026-12-12/center-1.json)|

每个方法共 5 次预热含第一次。随后按种子 2801、2802 分别打乱两遍整题顺序，全部 72 题串行，每题内 2、4、8 个子项合批。原生同一题最多 8 项；第 27 轮每项 3 个视图，本轮每项 2 个视图，最多 24、16 条序列。每种方法第一遍再按种子 2803 将全部 336 项打散，逐项调用。各次从准备好输入到返回动作且 MPS 同步，含分词、编码、读出与选择。使用 F89 按热测秒数求吞吐、最近秩分位数。首个请求不能代表清空操作系统文件缓存的冷启动。不同进程仍受系统缓存、温度和并发负载影响。驱动分配量在每次调用后读取，包括预热和单项，可能漏掉算子执行中的峰值。RSS 取 macOS 进程生命周期最高常驻字节数，两类内存都除以 $2^{30}$。没有把两者相加或换算为显卡显存要求。

## 核验及复现

[开发检查](evidence/factor-readouts-2026-12-12/checks.json)发现 473 项，排除会访问封存数据的 27 项，446 项通过，无文件访问拦截。每个方法 2 × 336 个整题内动作和 336 个逐项动作合计 4,032 个均与对应的离线记录一致。原生两遍直接加载真实 run-3 检查点。主结果、全表和公式在另一目录重建后逐字节一致。未进行论文模板编译。

在项目根目录复算已有数据。需要本地虚拟环境、原 run-3 文件供摘要校验及现有归档，无需重新推理。

```bash
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
p=.venv/bin/python
z=reports/evidence/factor-readouts-2026-12-12
set -e
out=$(mktemp -d)
$p scripts/audit_factor_readouts.py "$z" "$out/results.json"
cmp "$z/results.json" "$out/results.json"
$p scripts/tabulate_factor_readouts.py "$z" "$out/tables.md"
cmp reports/factor-readouts-tables-2026-12-12.md "$out/tables.md"
$p scripts/export_factor_equations.py "$out/equations.tex"
cmp reports/mathematical-methods-r28.tex "$out/equations.tex"
echo identical
$p scripts/verify_research_development.py --output "$out/checks.json"
```

重新测量需原本地 checkpoint 和宿主 MPS。运行前使用新目录，保留原文件。时间是新的观测，不应要求逐字节相同。

```bash
d=$(mktemp -d)
z=$(mktemp -d)
$p scripts/time_factor_readouts.py native 0 "$d" "$z/native-0.json"
$p scripts/run_factor_readouts.py "$d" "$z/local.json"
for arm in r27 r28; do $p scripts/time_factor_readouts.py "$arm" 0 "$d" "$z/$arm-0.json"; done
for arm in r28 r27 native; do $p scripts/time_factor_readouts.py "$arm" 1 "$d" "$z/$arm-1.json"; done
for mode in fit 0 1; do $p scripts/time_factor_followup.py "$d" "$z" "$mode"; done
$p scripts/audit_factor_readouts.py "$z" "$z/results.json"
$p scripts/tabulate_factor_readouts.py "$z" "$z/tables.md"
```
