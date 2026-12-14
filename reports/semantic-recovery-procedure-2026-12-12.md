# 第 30 轮　实验过程与复算

[结论](semantic-recovery-2026-12-12.md) · [全部对照](semantic-recovery-tables-2026-12-12.md) · [公式](mathematical-methods-r30.tex) · [清单](evidence/semantic-recovery-2026-12-12/manifest.json)

## 实际执行顺序

1. 2026-12-12 新加坡时间。检查 R29 清单、R24–28 的既有校验链、run-3 摘要及宿主 MPS。检查训练元数据时发现 v2 行仅有 group_id，统一沿用旧脚本映射，不修改语料。拟合前[固定方案](../docs/plans/2026-12-12-semantic-recovery.md) SHA-256 为 `3e4e85986837a30458279470973afd7d7169437ec17a4f77c7e894780d1887d0`。真实运行复用本机临时目录里第 29 轮的 heads.json 和 pairs.json，对照[上轮记录](evidence/weight-language-2026-12-12/fit.json)逐文件检查哈希。权重不随结果分发。
2. 21:02:15 启动[拟合](../scripts/semantic_recovery.py)。本机 Apple M3 Pro，macOS 27.2.1 arm64，PyTorch 2.11.0，设置 Torch CPU 线程数 2。MPS FP32 冻结 run-3，批上限 16，超过长度即报错。沿用 F07 掩码均值、L2 归一化，得到 768 维向量。按训练分区和历史摘要校验来源，按家族、对话、请求及规范化输入检查跨区重叠。新语言探针和训练末问核对大小写及空格归一化后的重合。检查不排除语义近似。开发真值用于核对与计分，不传给读出。未读取测试、挑战或校准样本，未新增训练行、改写失败样本或调阈值。
3. 合并 v2、v3 和 R28 origin 供各组共享编码，按 300、1,200、108 行依次编码一次，共 1,608 行。B 按领域名和族名排序后用 Python Random(3001) 依次在每领域抽 25 个完整族，再保留原行顺序。D 中的 108 行来自 18 对与 24 个三元组，各类 36 行。复用该来源时沿用 origin 的原问题与历史视图。v2、v3 使用已有 query、history 抽取，多轮中的助手文本保留角色前缀。非空历史与末句分两条 user 消息，空历史仅一条。输入不含类别、所属分组或理由。
4. [拟合和分数](evidence/semantic-recovery-2026-12-12/fit.json)存有训练 ID、输入摘要、标签及历史频数、训练正确数、各阶段计时和所有开发行的末句与实际使用分数。准备 10.608 秒，加载 4.072 秒，首次编码 0.336 秒，训练表示提取 15.188 秒，分别计时。CPU FP64 执行 F94、F95，岭回归解析求解带截距的加权回归，逻辑回归各组 3–5 个 Newton 步收敛，最大终止梯度绝对值低于 $10^{-9}$。单次拟合含求解，不含共享编码。分数过零视为可继续，旧路由的 retrieve、skip、clarify 顺序不变。F97 的 KL 仅作评价，未施加一致性训练。
5. 首先保存二分类头摘要，再按 short、long、binding、free、independent、direct、C_dev、N_dev、language 固定顺序生成分数。前六组合计 1,422 项，另有 96 项对象判断和 108 项原封语言诊断。开发离线打分分别编码末句和联合批次。最终路由用上轮归档 W 复算，旧面板逐项还原 W，语言按原编号和家族核对。C_dev、N_dev 仅统计是否需要澄清。全族正确指该族全部条件正确，整题正确要求所有子任务正确，二分类正确不要求区分取资料与跳过。独立长按原 24 个家族各三题重采样，沿用 F26、F27b 的数学形式与第 27 轮开发实现（种子 2701，10,000 次）。家族数不足正式协议的 30 个，分位范围只用于探索性敏感度分析，完整保留得失 ID。
6. 21:03:24 至 21:05:21 依次启动[六个计时进程](../scripts/time_semantic_recovery.py)。每次用同一输入和预先保存的线性层运行完整推理。顺序为 [W 一](evidence/semantic-recovery-2026-12-12/W-0.json)、[DR 一](evidence/semantic-recovery-2026-12-12/DR-0.json)、[DL 一](evidence/semantic-recovery-2026-12-12/DL-0.json)、[DL 二](evidence/semantic-recovery-2026-12-12/DL-1.json)、[DR 二](evidence/semantic-recovery-2026-12-12/DR-1.json)、[W 二](evidence/semantic-recovery-2026-12-12/W-1.json)。先读入清理后的输入及校验文件。加载计模型与读出参数到 MPS 同步，不含进程启动、依赖导入与上述核验。新进程不保证清空操作系统缓存。第一道 2 项请求和另四次预热不计入热测。
7. 每题 2、4、8 项各 24 题。题内合批，每项始终编码两个视图，含分词、CPU 读出、决策及 MPS 同步，排除拆题、文件写入和外部服务。无跨请求向量缓存。两遍整题各打乱 72 题，首遍额外独立打乱 336 个单项。按 F28 计算最近秩 P95，吞吐用调用数除以调用耗时之和。驱动为每次结束后的分配采样最大值，RSS 为 macOS 进程峰值，两者不可相加。另有开发复算在部分测量期间使用 CPU，未隔离系统负载。各组只有两遍整题和一遍单项，毫秒级差异不作提速结论。
8. 查看主比较后固定[补充历史消融 F98](../docs/plans/2026-12-12-semantic-recovery-followup.md)。仅复用已保存分数，无重拟合和额外计时。保持两个原始分支不动，只改变二分类是否看历史。逐项核对全输入路径与主结果一致。按应检索和应跳过拆分恢复对、展示个案亦属事后诊断。结果记录在 [results.json](evidence/semantic-recovery-2026-12-12/results.json) 的 followup 字段。训练分组与预测明细分别保存在 fit 和 results，时延原始文件含输入索引、答案、分流、时长与内存。
9. [复算程序](../scripts/audit_semantic_recovery.py)核对 3 × (2 × 336 + 336) = 3,024 个热测动作与旧分流，全部匹配，另核对首次及预热。开发检查发现 488 项，排除 27 项直接读取保留分区的测试，[461 项通过](evidence/semantic-recovery-2026-12-12/checks.json)，无文件访问拦截。含 8 项新增检查，覆盖梯度、解析边界、隔离、整族抽样、批量决策、复算、失败保留与公式。出现既有 Starlette 测试客户端弃用警告。复算结果、分项表和公式逐字节一致。F01–F98 含 102 个标签，未安装 XeLaTeX，未编译排版。

## 复算已归档分数

在项目根目录执行。需要原始 run-3 文件供摘要核对。复算会重建训练 ID 和开发输入以及计算统计，无需推理。临时文件不覆盖任何归档。

```bash
set -e
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
p=.venv/bin/python
u=reports/evidence/semantic-recovery-2026-12-12
tmp=$(mktemp -d)
cp "$u"/{fit,W-0,DR-0,DL-0,DL-1,DR-1,W-1}.json "$tmp/"
$p scripts/audit_semantic_recovery.py "$tmp"
cmp "$tmp/results.json" "$u/results.json"
PYTHONPATH=src:scripts $p -c 'from tabulate_semantic_recovery import render;print(render(),end="")' > "$tmp/tables.md"
cmp "$tmp/tables.md" reports/semantic-recovery-tables-2026-12-12.md
$p scripts/export_recovery_equations.py "$tmp/equations.tex"
cmp "$tmp/equations.tex" reports/mathematical-methods-r30.tex
$p scripts/verify_research_development.py --output "$tmp/checks.json"
```

## 重新加载宿主模型

沿用上面的离线环境。先按 R29 原脚本重建临时权重，摘要不符即停止。跨系统、库版本或不同数值实现若造成摘要变化，需要另存和审计新基线。测量值随缓存和机器状态变化。

```bash
d=$(mktemp -d)
out=$(mktemp -d)
$p scripts/fit_weight_language.py "$d/r29.json" "$d"
$p scripts/semantic_recovery.py "$out" "$d"
for arm in W DR DL; do $p scripts/time_semantic_recovery.py "$out" "$d" "$arm" 0; done
for arm in DL DR W; do $p scripts/time_semantic_recovery.py "$out" "$d" "$arm" 1; done
$p scripts/audit_semantic_recovery.py "$out"
```
