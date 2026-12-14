# R133–142 过程和复算

2026-12-13，新加坡时间。工作区本机 Apple M3 Pro，项目 .venv，Python 3.13、Laya 0.3.21，MPS FP32，CPU 两线程。沿用既有本地 run-3 和 R92、R122、R132 权重，未访问云端或调用生成服务。

## 过程记录

1. R133 阅读原计划、schema、累计回顾，校验上轮 55 个归档文件，宿主环境确认 MPS。R134 先写[设计](../docs/plans/r133-r142-single.md)，固定三类、U 处理、主候选及准入。
2. R135 手写 120 条单句和 32 组各两条上下文。R136 对每条消息保留角色并做 NFKC、小写、去标点空白后的输入碰撞审计，比较家族和会话 ID。无隔离删除。手写新题与旧题可能存在语义近似，未做独立人工标注。锁文件记录训练、旧域、新题、协议和三段脚本的 SHA-256。训练只读取训练内容，其他来源做文件摘要一致性检查。
3. R137 统一角色序列化，批量 24，最大 256 token，超出即失败。对带特殊符号的非填充位置做均池和 L2 归一化。训练两种视图合计 2,376 个唯一文本，17.77 秒。读出用 CPU FP64 正规方程求解，无梯度训练。V3 等量子集按域完整家族抽取，种子 137。五折按来源内家族打乱再轮转，种子 138。十个读出、折外分数和偏置搜索合计 0.20 秒。V2 在等源方案中每行权重为 V3 行的 4 倍。权重摘要在 [fit](evidence/r142/fit.json)。
4. R138 只传消息文本。R132 用旧适配器合并前文，原始旧域按行号复用已归档分数，直接和工具概率相加后再取最大。run-3 和策略只跑前 256 条，即 184 新输入和 72 条旧 V2。实际角色保留，检查无截断。禁用跳过时按本地策略把跳过转成检索。R132 新跑 256 条 1.70 秒，run-3 和策略 8.17 秒。岭回归评估两视图 7,224 个不同序列，编码 96.26 秒。批量时间包含复用，不能当作在线延迟。
5. R139 以每个请求的三路单一动作为单位，分数存 [scores](evidence/r142/scores.npz)。共 83,936 个动作，包含复用、派生策略与偏置动作。主比较双侧精确检验，仅该比较作正式研究主终点。重抽样用种子 142、10,000 次，分层单位为域内家族。R140 追加[排序可行性](../docs/plans/r140-ranking.md)，不回填训练。
6. R141 全短路径，三轮依次为 run3 / R132 / equal-full、R132 / equal-full / run3、equal-full / run3 / R132。每轮打乱种子 1410、1411、1412。每臂重新加载，包含本地权重加载与一致性检查，首请求用第 1 条，然后预热 6 条，再串行 184 条，同步 MPS，计时含短输入规划、分词、编码和动作选择，不含服务传输。加载后首次独立统计，无跨请求向量缓存。run3 热动作对齐比较用策略前结果，策略映射另验。
7. R142 [核验](evidence/r142/review.json)从分数按标量重新计数，检查全表、偏置、分位数、置信区间和准入。新增 10 项单测，合计 582 项通过，主动排除会读取保留集的 27 项，[文件访问审计](evidence/r142/checks.json)无拦截。随后对两个冻结头追加 736 条视图复算，其中历史 256 条，单句 480 条。复算独立于主评分。[公式](mathematical-methods-r133-r142.tex)

## 只读核验

项目根目录运行，前提为原工作区的旧开发档案和 run-3 策略文件仍在。锁文件以相对路径存储。

```sh
export PYTHONPATH="$PWD/src:$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2
p="$PWD/.venv/bin/python"
"$p" scripts/verify_binding_cycle.py
"$p" scripts/verify_single_cycle.py
"$p" -m unittest discover -s tests -p test_single_cycle.py
```

## 独立副本重跑

仅在新副本中运行，保留已锁定的输入、协议、旧档案及本地所需权重，R142 目录初始只放 singles.txt 和 history.txt。原归档不要覆盖。下列命令要求宿主可用 MPS，沿用上面环境。性能和二进制文件哈希可能变化。

```sh
mkdir -p checkpoints/r142
"$p" scripts/r133_input.py
(
  cd checkpoints/r142
  "$p" ../../scripts/r137_fit.py
  "$p" ../../scripts/r138_eval.py
)
"$p" scripts/r139_score.py
"$p" scripts/r140_rank.py
(
  cd checkpoints/r142
  "$p" ../../scripts/r141_time.py
  "$p" ../../scripts/r142_history.py
)
"$p" scripts/r142_review.py --record
"$p" scripts/r142_tables.py
"$p" scripts/verify_research_development.py --output reports/evidence/r142/checks.json
```
