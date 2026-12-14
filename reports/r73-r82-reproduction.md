# 第 73–82 轮执行记录与复现

2026-12-13，新加坡时间。项目 .venv，macOS 27.2.1，Apple M3 Pro，Torch 2.11.0。宿主进程确认 MPS 可用。研究进程继续用 checkpoints/r47/lib 下的 Laya 0.6.0、vegaml 0.20.8 和固定 run-3 编码器，未修改项目默认 Laya、API、路由或服务。仅用本机，未重启云实例。[主文](r73-r82-cross.md) · [预登记](../docs/plans/r73-r82-cross.md) · [公式](mathematical-methods-r73-r82.tex) · [清单](evidence/r73-r82-manifest.json)

## 一、按执行时间核对

|本地时间|过程与检查|记录|
|---|---|---|
|11:07–11:10|核对前 72 轮，确定共同主终点和独立确认协议。两名 AI 作者分别写 Pine、Reef，作者不读训练、对方数据或模型。主研究另写 48 族训练。原始训练脚本第一次导入训练依赖时缺少 vegaml，已把纯数据准备改用无模型的 r52_evaluate。|[训练原文](evidence/r82/train.json) · [Pine](evidence/r82/Pine.jsonl) · [Reef](evidence/r82/Reef.jsonl)|
|11:10–11:11|固定 1,440 项新面板。每族 5 种问法 × 6 种背景，内含 16 个主输入。主问句及四段材料分别打乱，第三位 AI 每族独立填 4×4 动作，对照盲包哈希 768 项一致。审阅者另标出编号 15、19、23、41，涉及实例实际属性、指定记录、领取指引等读法，先于确认推理登记。|[盲核答案](evidence/r82/second.json) · [边界家族](evidence/r82/boundaries.json)|
|11:11–11:12|先保存设计哈希并训练。清理局部变量名及导入格式后再运行一次。第二次在训练前重新锁定实现、计划和边界列表。两次 54 个权重文件逐一同哈希。与 R72 旧三种子重训参数最大绝对差均 0。|[设计](evidence/r82/design.json) · [两次权重摘要](evidence/r82/repeat-fit.json) · [逐步损失](evidence/r82/fit.json)|
|11:12:37–11:12:49|校验设计、训练和盲核并冻结面板。批量编码 1,360 个不同问题，按长度再按原文排序，批大小 16，最长 39 tokens，读取器加载 3.043 秒，首条 90.87 ms，去重编码 5.431 秒。|[锁定文件](evidence/r82/lock.json) · [设备与概率哈希](evidence/r82/infer.json)|
|11:13–11:14|另进程串行计时，离线复算。新输入 1,440，R72 材料 2,880，历史系统回归 4,992，语言 108，压力 64。54×9,484 共 512,136 条概率向量。旧四组×三种子执行差异均 0。|[逐请求原始计时](evidence/r82/timing.json) · [回放核对](evidence/r82/replay.json)|
|11:14–11:16|开发测试 538 项通过。主检验解盲后，发现动态数字与作者重合。先写[会话标记诊断](../docs/plans/r81-id.md)，再写[输入块诊断](../docs/plans/r81-channels.md)，分别推理 25,344 和 73,728 次。三套记录合计 611,208 次，包含重复和干预输入，不代表独立样本量。|[检查](evidence/r82/checks.json) · [标记](evidence/r82/id.json) · [通道](evidence/r82/channels.json)|
|11:17 起|独立比较四类原概率核算 A、B、敏感性、三种子配对胜负和 p 值，绘制逐臂表并回顾历次结论。|[表格](r82-tables.md) · [回顾](r01-r82-review.md)|

隔离审计检查新题内部规范化问题、单段材料不重复，与 16,492 个旧及新增拟合和开发输入的问句及整段背景无规范化精确匹配。该检查没有穷尽段内近义改写。新增训练的 48 族各一组，未参与确认。旧开发、正式评测、客户数据未进入拟合。没有按主面板成绩选择阈值或权重。AI 盲核对同族材料同时可见，不能替代人类独立标注。

## 二、训练、计分与计时

- 旧训练使用 R48 的 64 个 fit 关联组，取 3,840 个原项，按 R67 全开 D/M/N 及固定撤销项得到 5,120 个训练位置。对原请求的多个子项按请求大小的倒数加权，新增各位置各用独立请求号。补充两臂各增加检索 288、直接 96、工具 384、澄清 0，旧 640 个澄清在总曝光中被稀释。两个扩充臂各 5,888 项。每周期打乱，批 128，240 步。旧组平均见 6 遍，扩充组约 5.217 遍。组大小不同导致原组与扩充组之间的比较同时包含类别比例、相对权重及曝光变化。
- 问题编码取掩码均值、归一化，768 维。旧拟合向量读取哈希验证过的 B-train.npz。新训练 192 种问法另在 MPS FP32 编码，加载 3.525 秒，编码 1.047 秒，最长 37 tokens。背景只进词面特征，20 为从 0 开始的时间列。50 或 63 维重复 16 遍，与问题向量拼接为 1,568 或 1,776 维。式 F175–178。缩放只用训练均值和总体标准差，后者小于 0.0001 则用 1。候选与对照的网络输入宽度不同，保持相同种子不能保证初始权重逐元素相同。
- CPU FP32，2 线程。32 隐单元 GELU 条件链，按澄清、实时工具、直接处理的条件概率计算四类概率，余量归检索。沿用 F146–147 请求加权负对数似然，AdamW，学习率 0.001，衰减 0.01。三个固定种子 42、17、73。54 个头计入标准化与优化共 8.451 秒，不含特征、编码和写盘。对照与候选前后各 40 步平均损失为 0.4915→0.0269 和 0.5393→0.0446，目标分布不同。
- 概率列依次为 retrieve、direct、live_tool、clarify。将中间两类求和为 skip 后取三路最大值，若 skip 胜出再在内部比较。A、B、精确检验、重采样和配对均值用 F179–182。10,000 次分层回抽，随机种子 7201。四格联合判据另要求收益至少 10 点以及复现、旧任务和速度条件。两项共同通过才算成功。未对探索性切片宣称显著性。
- 计时只对锁定的两个主头，每遍每条路径 5 个暖机请求（首题另报），192 个单项和 2/4/8 项各 16 个热请求。种子 8001–8004 按遍打乱并轮换顺序，1,920 个热请求、40 个启动与预热请求。每项都走真实请求拆分、分词、MPS 编码、无跨请求缓存的文本计算、CPU 分类、动作合并及同步。加载、网络、检索、执行工具和生成均在计时外。最近秩分位数与 F155 一致。对照先进入共享读取器，首题不能直接比较。对齐、离线动作差和单次调用异常均为 0。
- 标记和输入通道重跑最长分别 47、46 tokens，均低于 256 上限。诊断共 33 和 96 个概率矩阵，存储顺序按家族、s0/s1/l0/l1、有效/提及/错条件/过期。所有原问动作与主试验相同，通道 000、111、110 各种子都与第一次诊断中纯字母、编号和交互位恢复一致。F183–184。完整概率与脚本哈希见清单。

## 三、仅复算归档

在保留项目相对路径的工作副本执行，依赖 R72 归档，既有脚本和项目 .venv。无需模型、下载或 MPS。计时只汇总原记录。复算会写派生文件，勿在唯一原件上重训或改变清单。

```sh
export PYTHONPATH="$PWD/src:$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
p="$PWD/.venv/bin/python"
"$p" scripts/verify_assertion_cycle.py
"$p" scripts/verify_cross_cycle.py
"$p" scripts/r81_score.py
"$p" scripts/r81_id.py
"$p" scripts/r81_channels.py
"$p" scripts/r82_tables.py
"$p" scripts/verify_cross_cycle.py
"$p" -m unittest discover -s tests -p test_cross_cycle.py
```

## 四、在独立副本重训

额外要求原 run-3、旧工作区 train.json 和 B-train.npz、R72 三个 new-111-0-8 权重和隔离库。详见[上轮复现](r63-r72-reproduction.md)。使用上一段的环境变量，另设置如下。保持已封存的作者输入、设计和盲核。若盲包哈希变化，旧答案不能沿用。重新测量耗时必然改变文件哈希，另建副本保留原证据。

```sh
export RUN3="$PWD/checkpoints/run-3"
export OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2
export PYTHONPATH="$PWD/checkpoints/r47/lib:$PYTHONPATH"
mkdir -p checkpoints/r82
"$p" scripts/r73_train.py
"$p" scripts/r74_panel.py prepare
(cd checkpoints/r82 && "$p" ../../scripts/r76_fit.py)
"$p" scripts/r74_panel.py seal
(cd checkpoints/r82 && "$p" ../../scripts/r79_infer.py)
(cd checkpoints/r82 && "$p" ../../scripts/r80_time.py)
"$p" scripts/r81_score.py
(cd checkpoints/r82 && "$p" ../../scripts/r81_id.py --infer)
(cd checkpoints/r82 && "$p" ../../scripts/r81_channels.py --infer)
"$p" scripts/r82_tables.py
```
