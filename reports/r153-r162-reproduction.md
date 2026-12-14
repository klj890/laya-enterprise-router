# R153–162 过程与复算

2026-12-13，新加坡时间，Apple M3 Pro，项目 .venv，Laya 0.3.21，MPS FP32 冻结编码，CPU FP64 读出，线程数 2。沿用本地已有模型。未使用云端或付费 API。[预登记](../docs/plans/r153-r162-positive.md) · [主结果](r153-r162-positive.md) · [数学公式](mathematical-methods-r153-r162.tex)

1. R153 复核 R152 的 36 个归档文件和宿主 MPS。按[写作协议](../docs/plans/r153-authors.md)独立撰写 [Ink](evidence/r162/Ink.txt)、[Coral](evidence/r162/Coral.txt)、[Orbit](evidence/r162/Orbit.txt) 和 [Vale](evidence/r162/Vale.txt)。前三份分别由已有的三个独立工作上下文撰写，主作者编写第四份。不同子领域覆盖渡轮、巴士、停车、铁路货运等。未做独立人工盲标。行的 R 和 S 列顺序固定，推理只读取消息内容，不传行号、类型、关键词字段、标签或同组另一句。
2. R154 在模型拟合前独立编码已冻结的 8,240 条旧输入，105.77 秒。缓存形状 8240×768，仅供旧域推理。训练路径不读缓存向量。[缓存指纹](evidence/r162/cache.json)。R155 新输入 896 条，400 组有 399 个不同关键词，“寄存”分别用于烘焙与滑雪板。全文去标点、空白、大小写、NFKC 后保留角色，对训练 1,500、新 896 和旧 8,240 条共 10,636 个输入审计，无重复或标签冲突，家族和会话 ID 无训练开发交叉。无删题。首份清单后改正模块重导出与未使用导入，拟合前重新冻结。两份哈希仅 r153_inputs.py 和 r159_eval.py 不同。[初版](evidence/r162/prelint-lock.json) · [正式锁](evidence/r162/lock.json)
3. R156 冻结 run-3 编码器，消息保留角色、长度排序、每批 24、含特殊 token 的掩码均池和 L2 归一化，超 256 token 失败。训练编码 12.26 秒。沿用 R152 的五折家族划分（种子 138），外折训练部分再用余下四折交叉拟合，最终全量按五折。共 25 次岭回归，[困难度](evidence/r162/mining.npz)与上轮一致。仅训练分区用于读出拟合，编码器有历史训练背景。
4. R157 按 F266–269 做八臂对照，每个正例 64 个有放回负例，固定种子 146，按负例权重抽取，迭代中不变。CPU 双精度 L-BFGS 全批、零初始化、强 Wolfe 线搜索。40 次外折与 8 次全量合计 48 次，其中 46 次达到 60 步限制。[优化轨迹](evidence/r162/optimization.json)每一步记录总目标、交叉熵、最大绝对梯度，含线搜索。八个全训练解分别再求解最多 180 步，额外 23–64 步，最大目标下降约 0.000041，按原偏置共 12,000 个训练动作均不变。未使用延长解重新评分或选择参数。[稳定性](evidence/r162/continuation.json)
5. R158 偏置用 F260 的训练折外逐来源缺口，网格 161 点。含拟合、选择、序列化到首次保存共 5.48 秒，不含编码和延长检查。[折外分数](evidence/r162/oof.npz) · [偏置网格](evidence/r162/grid.json) · [训练和权重指纹](evidence/r162/fit.json)
6. R159 新输入编码 4.68 秒，旧缓存加载及全部线性读出约 0.10 秒，run-3 新题原始与策略回放 23.31 秒。R152、R142、V2 在旧归档动作全部复现。重拟合 neg-smooth 与 R152 在 9,136 条上的最大绝对分差为零。19×9,136 加 2×896 共 175,376 个动作，包含派生策略与零偏置结果，不能当作独立样本数。[推理元数据](evidence/r162/infer.json) · [原始分数](evidence/r162/scores.npz)
7. R160 预定比较见 F262、F273–275。每个作者×域×类型层有五个家族，层内有放回抽五个，配对两端一起抽，C 每作者每域另成一层。种子 162，共 10,000 次。每次重新计算第 380 高的 R 分数和并列负例。区间记录的顺序依次是最低误查率、正确率、召回、双对率。16 个 U 和旧 8 个 U 的分数保留，不参与点估计。[分层结果](evidence/r162/metrics.json) · [事后诊断设计](../docs/plans/r160-pair-check.md) · [同词对照](evidence/r162/pairs.json)
8. R161 按预定分层取每种配对的第一组两句及各作者每域第一条 C，共 176 条。共享加载，三次首请求都用第一行，先跑臂按 R152、主候选、R152 轮换。每遍另预热 12 次，种子 1610–1612 打乱热输入，同题两头交错先后并分别完整编码。同步 MPS，含短输入分词规划、编码和动作，不含网络与实际检索。[逐请求时长](evidence/r162/trials.json)
9. R162 独立逐条排序计完整并列块，核对混淆矩阵、两种排序界、偏置、家族配对分解、定时动作和各项准入。新增 8 项单测，599 项通过，排除 27 项会读取保留数据的测试，文件访问审计无拦截。正式校准、测试和挑战集未用于研究。[测试](evidence/r162/checks.json) · [核验](evidence/r162/review.json)

## 只读验证

原工作区需保留旧归档及本地头。项目根目录运行。

```sh
export PYTHONPATH="$PWD/src:$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2
p="$PWD/.venv/bin/python"
"$p" scripts/verify_rank_cycle.py
"$p" scripts/verify_positive_cycle.py
"$p" -m unittest discover -s tests -p test_positive_cycle.py
```

## 独立副本重跑

在含既有权重、旧档案的独立副本重跑，r162 证据目录仅放四份作者 txt 文件，不覆盖原归档。需要宿主 MPS。时间和二进制文件指纹可能变化。首次静态检查前的锁文件仅记录原始过程，不参与计算。

```sh
mkdir -p checkpoints/r162
(cd checkpoints/r162 && "$p" ../../scripts/r154_cache.py)
"$p" scripts/r153_inputs.py
(
  cd checkpoints/r162
  "$p" ../../scripts/r156_train.py
  "$p" ../../scripts/r159_eval.py
  "$p" ../../scripts/r161_latency.py
)
"$p" scripts/r160_score.py
"$p" scripts/r160_pairs.py
"$p" scripts/r162_review.py --record
"$p" scripts/r162_tables.py
"$p" scripts/verify_research_development.py --output reports/evidence/r162/checks.json
```
