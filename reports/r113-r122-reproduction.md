# R113–122 实验流程和复现

[研究报告](r113-r122-events.md) · [设计](../docs/plans/r113-r122-events.md) · [公式](mathematical-methods-r113-r122.tex) · [原始文件](evidence/r122/)

## 时间线与证据边界

2026-12-13，新加坡时间。基线 R92 为 consistent-split-restore-42，采用项目原 run-3 编码器和旧的 scope 问句清理、77 维词面特征。加载时检查上期清单、模型 SHA 与既有 fit 记录。主环境 macOS 27.2.1、Apple M3 Pro、Python 3.13.2、PyTorch 2.11.0、NumPy 2.5.3、Laya 0.3.21。R47 依赖目录追加至搜索路径末尾，仅供既有模块导入。原始文件与执行参数见 [design](evidence/r122/design.json)、[环境](evidence/r122/environment.json)和[封题哈希](evidence/r122/lock.json)。日志时间与资源数据仅供本次本机运行参考。

1. **12:57–13:03，R113–116。** 先验证 R112 的 67 个归档文件与主机 MPS。独立作者按相同 8 个业务领域撰写，作者互不参照。本地构造训练分区，先锁定输入与训练脚本，模型训练过程不读新作者文件。R47 的 7,680 个位置只使用指定 fit 的 3,840 行。另复用旧 Fit00–47 的业务事实，每族两种对象命名，各 29 态。每族两组属于同一训练分区，分组号仅用于构造批次和损失。训练共 6,624 行。训练问题、历史和标签见 [train.gz](evidence/r122/train.gz)。本期未增加真实数据。
2. **13:03–13:05，R117–118。** 训练 4,619 个不同输入段，MPS FP32，最长 44 token，编码 19.23 秒。缓存仅用于离线训练及质量对照。每个训练头记录全部 12 轮的损失分解及裁剪前梯度范数，36 臂合计拟合及保存约 4.25 秒，含首个优化器初始化开销。[训练编码](evidence/r122/train-encode.json) · [逐轮损失和模型 SHA](evidence/r122/fit.json)
3. **作者定稿。** 初次组装时发现 Lake 还在校稿，18 个派生输入变化。正式抽查前从三份定稿全量重建，并检查重建一致性。每个作者、领域取第 2 和第 5 族的 good、field、revoke、restore、distract、both、pick、live_good，固定种子 11401 打乱，分别给另一作者核验，只见序号和文本。Cedar 审 Flint、Flint 审 Lake、Lake 审 Cedar。作者了解设计，盲核只对来源标签和预测盲，非外部独立判定。主标签无变化。每域按 a/b 先后交替，每作者每域各选 a、b 三次。144 句 typo 原文等长且仅一个字符变化，mix 均有拉丁字符。问题和历史经 NFKC、大小写折叠、仅保留字母数字后，4,176 种状态无完全重复，问句与本次训练及两组回归共 8,112 个位置无精确重合。未证明语义无重合。[清单](evidence/r122/inventory.json)
4. **13:05–13:08，R119–121。** 对照训练和盲核均完成再封题，编码 4,741 个不同输入段，最长 49 token，MPS FP32 耗时 20.61 秒。R92、R102 各复核 R112 主集原四类动作 720 个，完全一致。R102 仅作管线核验。R92 加 36 个头，37 × 5,664 = 209,568 组四列概率。前 4,176 行为新题，接下来 720 行为旧主题，最后 768 行为原 system 八任务。所有头共用相同批量向量，不将批量时间当串行延迟。[分数](evidence/r122/scores.npz) · [历史输入](evidence/r122/old.gz) · [新输入](evidence/r122/panel.gz) · [读取行号](evidence/r122/trace.gz)
5. **R120 补充。** 看到无关撤销退化后，在原有权重上增加 144 × 4 × 2 = 1,152 个动作，含原撤销的回放。两份证据按奇偶排列，两条撤销按四族内前二或后二排列。配对双方只改通知的对象专名。独立于原榜计分。[登记](../docs/plans/r120-target.md)
6. **R122。** 重算概率列的最大路由、各状态及主终点计数、错误索引、时间分位数和替换对照。另在不含权重和既存目标文件的临时目录用相同统计脚本重建四份结果。前者是独立计数实现，后者检查可复算性，二者都未再训练模型。[动作复查](evidence/r122/replay.json) · [开发测试](evidence/r122/checks.json)

## 模型与计算

- **表示。** 清理末问后将单位范数向量与原词面特征送入 R92。原始四路概率截到下限 0.0001 后取对数。修正头统一读取四个对数分数和 77 维词面。末行臂将最后一行规范化并将字符 1–3 元组 CRC32 散列至 128 桶，L2 归一化。事件臂额外 40 维，候选证据按 F218 评分，跳过疑似引用、更新和并列选择语句。对更新按 F219–220 读最后相关状态，遇到并列时另记录最后一次选择或撤回。词表、先后和强弱匹配均在 [r115_events.py](../scripts/r115_events.py)，不读标签、对象列或人工支持行。分别编码臂以原词面排序第一的历史段为候选证据，最后一条不同位置的段为候选更新，缺失填零。两段分别压为 64 个连续 12 维块和，再加入三个内积、两个范数。未编码历史的全部段。不能将此方案代表所有语义匹配模型。
- **拟合。** CPU FP32，2 线程，输入按当前训练列均值和标准差归一化，标准差最小 0.05，截断到 ±5。32 隐单元 GELU，输出四路残差。AdamW 学习率 0.003，权重衰减 0.01，梯度范数上限 1。每步 8 组完整 29 态和 320 个旧位置，共 552 行。每轮重排，12 步 × 12 轮，保存末步。每个种子 42、17、73 的样本顺序在各臂相同。交叉熵按位置平均。方向项覆盖 good/revoke、revoke/restore、both/pick、pick/cancel、cancel/again、choose/switch、good/other、good/field。负对照约束 good 与 distract、quote、keep、neg 的一致性，另有 before/after 和 live/live_revoked。细节见 F221–224 及 [r117_fit.py](../scripts/r117_fit.py)。
- **评价。** F205 先合并直接答与工具，跳过获胜再拆分。主指标 F225。固定随机种子 12001。按 24 个作者和领域交叉单元各抽 6 族，有放回抽 10,000 次。双侧符号检验对 144 个完整家族独立翻转，99,999 次，加一修正。主臂固定，对其余 35 个头不做显著性排名。误工具分母是 3,744 个不应调用工具的判断。支持行只表示可能提供原答案的行，即使规则已被撤销仍保留原行。事件行是最后应适用的更新，含否定撤销和明确仍有效。原文不存在对应行时标 0。指代检查是否选到只含目标专名的来源行。关闭训练后的统计脚本不需要模型目录。
- **计时。** 每族按族序号模 29 取一个单题，另取旧 2/4/8 任务各 16 题。三轮固定顺序、逆序、轮转，种子 12100–12102 打乱请求。每臂重载后首调一次，预热六次，再串行 192 次，共 2,880 个热请求。测规划、分词、一次批量编码、读出和合并，MPS 同步，禁跨请求向量缓存。首调可能复用系统缓存。记录每组结束时 MPS 分配、驱动占用及共享进程累计峰值，不能按模型相减解释峰值。R92 与事件臂采样分配均约 1,228 MiB。独立编码臂增加批量输入，未增加 API 调用次数。[试次](evidence/r122/timing.json) · [计时汇总](evidence/r122/latency.json)

## 本地命令

项目根目录只读检查，临时目录自动清理。需要项目 .venv。复查动作不需 MPS。

```sh
export PYTHONPATH="$PWD/src:$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2
p="$PWD/.venv/bin/python"
"$p" scripts/verify_event_cycle.py
"$p" scripts/r122_isolated.py
"$p" -m unittest discover -s tests -p 'test_event_cycle.py'
```

完整实验会改写文件，只在独立工作副本中复跑。需本地 R47 训练输入和隔离依赖、run-3、上期锁定的头和数据、作者及盲核定稿、design.json。保留原始 design.json 验证训练与脚本哈希。新一次训练与测速会产生新的模型和时间记录，不能覆盖原始归档。所有 .gz 均为 gzip 压缩的 UTF-8 JSON。

```sh
set -e
mkdir -p checkpoints/r122
"$p" scripts/r113_data.py train
"$p" scripts/r113_data.py prepare
(
  cd checkpoints/r122
  "$p" ../../scripts/r116_encode.py train
  "$p" ../../scripts/r117_fit.py
  "$p" ../../scripts/r113_data.py lock
  "$p" ../../scripts/r116_encode.py eval
  "$p" ../../scripts/r119_infer.py
  "$p" ../../scripts/r121_time.py
  "$p" ../../scripts/r120_target.py
)
"$p" scripts/r120_score.py
"$p" scripts/r122_replay.py
"$p" scripts/r122_tables.py
"$p" scripts/r122_isolated.py
```
