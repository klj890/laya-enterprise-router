# R143–152 实验过程和复算

2026-12-13，新加坡时间。本机 Apple M3 Pro，项目 .venv，Laya 0.3.21，PyTorch MPS FP32 编码器，CPU 双精度新读出，线程数 2。使用已有本地权重，未使用云端、付费 API 或真实数据。代码见 [scripts](../scripts/)，数据与结果见[证据目录](evidence/r152/)。

1. R143 核验上轮 33 个归档文件，检查原 schema 与宿主 MPS。写入[预登记](../docs/plans/r143-r152-ranking.md)。R144 先写六域 [144 条单句](evidence/r152/new.txt)及[24 对历史](evidence/r152/context.txt)，记录 6 个 U 理由。独立作者来源只在 R112 的历史开发档案。R145 组装 8,240 行开发输入，加 1,500 行训练共 9,740 个唯一规范化完整输入。NFKC、小写、去标点与空白、保留角色。训练和开发无家族或会话 ID 重叠，末问在两边也无规范化相等。不能保证语义完全独立，题材和作者可能相关。[哈希锁](evidence/r152/lock.json)
2. R146 训练按 V2、V3 各自家族排序后用种子 138 打乱，轮转分五折。按长度排序批量 24，不截断。全输入角色序列化、含特殊 token 的掩码均池与 L2 归一化沿用 F243，训练编码 12.57 秒。内层交叉拟合用等源岭回归，惩罚 0.001，仅用其余家族挖掘困难负例。每个外折内轮转余下四折，全量用五折，共 25 次岭拟合。[挖掘分数](evidence/r152/mining.npz)
3. R147 固定训练行数和家族，按预登记做八组全批 L-BFGS。每个训练折与每个臂用相同种子 146 重新采样负例，负例分布随权重改变。线搜索采用强 Wolfe 条件。40 次外折加 8 次全量，含内折、偏置搜索及保存共 4.39 秒。三类加权交叉熵、检索排序损失及正则见 F254–259。[优化轨迹](evidence/r152/optimization.json)中每个三元组为总目标、交叉熵、最大绝对梯度，包含线搜索试探和最后一次复算。
4. R148 在[训练折外分数](evidence/r152/oof.npz)上按来源评估每臂 161 个统一偏置，按 F260 选择。[网格](evidence/r152/grid.json)和[权重摘要](evidence/r152/fit.json)已保存。所有拟合都到达 60 步限制，在查看开发成绩前登记[稳定性检查](../docs/plans/r148-solver.md)。完成开发编码后在原训练数据从八个全量解重启求解，最多 180 步。目标下降最大 0.0000519，12,000 次训练动作比较共 2 条变化。主候选再迭代 52 步下降 0.00000115，动作未变。未重跑外折、未使用延长解做模型选择。[结果](evidence/r152/continuation.json)
5. R149 载入冻结头。新旧全体按相同消息编码 105.85 秒，读出与去历史对照 0.94 秒，额外 R132、run-3 新题对照共 7.01 秒。旧 R142 与 V2 岭头在 6,944 条历史归档输入上动作逐项复现，最大分数绝对差小于 0.0000015。[推理元数据](evidence/r152/infer.json)及[逐条分数](evidence/r152/scores.npz)含 18×8,240 和 4×192，共 149,088 个动作，包含不同偏置和策略复用，并非独立样本数。正式 run-3 策略读取本地 policy 文件，禁用自动跳过，回退检索。
6. R150 单句按域和真实类分层，历史按域整族重抽，种子 152，每组 10,000 次。每次重新算两臂排序边界，保留并列。首次单测发现极小模拟样本重抽可能抽不到正例，修正为仅对该次排序指标记缺失，准确率照算并记录有效次数。实测两面板各 10,000 次均有效。另做[事后尾部诊断](../docs/plans/r150-tail.md)，保留原题及判分。[计数与区间](evidence/r152/metrics.json)
7. R151 加载所有新头和两个岭头，三次共享加载。每遍首请求后预热 12 次，种子 1510–1512 打乱 192 条新题，每个请求两头轮流先跑，各自重新规划短路径并编码。同步设备计时。每头每遍 144 条单句含 U、48 条历史。所有 1,152 次热态动作与批推一致。[试次](evidence/r152/trials.json)
8. R152 从逐条分数按标量累计完整并列块，独立复核所有主面板的混淆矩阵及两种排序界。复算偏置、表格、尾部敏感性、计时与准入。[核验](evidence/r152/review.json)及[开发测试](evidence/r152/checks.json)保存。新增 9 项测试，共 591 项通过，排除 27 项涉及正式保留分区的测试，文件访问审计无拦截。未改生产推理代码或服务。

## 只读核验

在原项目根目录，需要保留已有旧归档、训练文件、R142 本地头和 run-3 策略。

```sh
export PYTHONPATH="$PWD/src:$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2
p="$PWD/.venv/bin/python"
"$p" scripts/verify_single_cycle.py
"$p" scripts/verify_rank_cycle.py
"$p" -m unittest discover -s tests -p test_rank_cycle.py
```

## 独立副本重跑

仅在独立副本重跑，不覆盖既有记录。保留旧归档、原代码及本地检查点，r152 证据目录仅放 new.txt 和 context.txt 两份输入。需宿主 MPS，环境沿用以上设置。二进制哈希与时间可能变化。

```sh
mkdir -p checkpoints/r152
"$p" scripts/r143_data.py
(
  cd checkpoints/r152
  "$p" ../../scripts/r146_fit.py
  "$p" ../../scripts/r149_eval.py
  "$p" ../../scripts/r148_stability.py
  "$p" ../../scripts/r151_latency.py
)
"$p" scripts/r150_score.py
"$p" scripts/r150_tail.py
"$p" scripts/r152_review.py --record
"$p" scripts/r152_tables.py
"$p" scripts/verify_research_development.py --output reports/evidence/r152/checks.json
```
