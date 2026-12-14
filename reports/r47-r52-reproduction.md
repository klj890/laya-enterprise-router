# 第 47–52 轮执行日志与复算

2026-12-13，时间为新加坡时间。参见[方案](../docs/plans/r47-r52-laya.md)、[执行补充](../docs/plans/r47-r52-execution.md)、[主报告](r47-r52-laya.md)、[公式 F144–156](mathematical-methods-r47-r52.tex)。本轮仅做合成开发研究。无正式测试、挑战集评分、生产服务改动或付费推理 API。

## 离线复算

从仓库根目录运行。使用项目 .venv，不必启动 GPU 或下载 Vega。输入恢复仅补齐缺失的工作文件，要求原 run-3 schema 及先前归档在场，遇到内容冲突即停。评分写回同名派生表，原始预测不变。哈希校验以本次环境生成的文件为准，不把浮点数跨平台位级一致当成理论保证。

```sh
export PYTHONPATH=src:scripts PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
p=.venv/bin/python
$p scripts/verify_rule_validity.py
$p scripts/verify_dual_laya.py --restore
$p scripts/r52_north.py --check
$p scripts/r52_south.py --check
$p scripts/r52_evaluate.py
$p scripts/r52_audit.py
$p scripts/r52_tables.py
$p scripts/verify_dual_laya.py
$p -m unittest discover -s tests -p test_laya_dual_research.py
```

[归档清单](evidence/r47-r52-manifest.json)包含压缩输入、原始四类概率、两次冻结、结果表、实现和测试。`r52_evaluate.py` 负责动作、预测集合、按族配对、切片与计时。`r52_audit.py` 单独使用 log-softmax 重算校准网格和次序统计量，读原始概率复核两套分类头的主终点、各宽度错误分布与 576 次热计时。`r52_tables.py` 只读取结果。独立脚本核算不等同于第二次独立训练。`scripts/verify_research_development.py --output reports/evidence/r52/checks.json` 对 Python 文件访问设保护，发现 542 项，排除会直接访问保留分区的 27 项，其余 515 项通过。[逐项排除记录](evidence/r52/checks.json)

## 执行顺序

1. 在宿主确认 MPS。Apple M3 Pro，18 GB 统一内存，Torch 2.11.0，FP32，两条 CPU 线程。先用原项目依赖运行 `.venv/bin/python scripts/r47_versions.py`，再用 `PYTHONPATH=checkpoints/r47/lib:src:scripts .venv/bin/python scripts/r47_versions.py`。隔离目录装 Laya 0.6.0 和 vegaml 0.20.8，未升级 .venv。每次显式加载原 run-3，按 v3 validation 文件顺序取 240 条，固定 schema、温度、256/128 编码参数。单条首次，另 4 条预热，然后批大小 8 跑全量。两次同机串行，文件缓存和编译可影响第二次读数。
2. `scripts/r48_panels.py train` 先用旧训练视图 7,712 项复现按行分割，再按本次方案导出 7,680 项。训练族和温度、共形组严格互斥。[分配记录](evidence/r48/partition.json)和[第一次冻结](evidence/r48/lock.json)约束训练代码、面板和参数。`r52_north.py` 和 `r52_south.py` 各自从未见本次得分的作者接收 96 个新族，`--freeze` 只允许首次生成。`r48_panels.py confirm` 复核重复、冲突和跨来源近邻。`r52_freeze.py` 写出[第二次冻结](evidence/r52/lock.json)和运行输入校验表。构建脚本含排他写入，重建原始数据请在独立副本执行。
3. `r52_blind.py pack` 用种子 5213 打乱主行两侧、原文八项和恢复八项的 384 个请求。独立 AI 只读材料和问题，返回[四类编码](evidence/r52/second.json)。`r52_blind.py score` 对齐共 1,280 项。[复核记录](evidence/r52/review.json)无分歧。没有据此删题、改标签或调参。两个作者和复核者均为 AI，模板结构及共享标注约定可能高估一致性。
4. 本机 B 路先以 MPS 冻结编码，再用 CPU 拟合和评分，保留[本机概率与配置](evidence/r48/mps)。本机权重下载约 0.2 MB/s，中止大文件传输。经本轮授权仅重启原单张 L4。云端已有 run-3，校验 safetensors SHA-256 为 `bcef88d944f676adfe4f53b1d4d570142c36887954466cd3a6bfc94d4bf880d9`。传输合成开发面板、固定任务定义、脚本和校验清单。未传企业记录、正式测试或其他本地模型。保留实例磁盘。
5. [资产清单](evidence/r48/assets.json)固定 Vega-U 和 Qwen3.5-0.8B 的提交与 13 个文件，云端 `r48_assets.py assets.json` 对大文件作 SHA-256、普通文件作 Git blob 校验。原远端 Python 没有 pip，实际用该机既有 uv 进行隔离安装，代替 `r52_run.sh setup` 的 pip 步骤。基础 Python 3.13.18，包与驱动见 [packages](evidence/r52/cloud/packages.txt)、[overlay](evidence/r52/cloud/overlay.txt)、[GPU](evidence/r52/cloud/gpu.txt)。在全新工作目录使用相同的 11 个冻结输入及 code.sha256、指定兼容的 Python 和原 run-3 绝对路径后，可按下列命令重建。此段需要自行具备已授权的 CUDA 环境。

```sh
uv pip install --python "$P" --no-deps --target lib laya==0.6.0 vegaml==0.20.8
uv pip install --python "$P" --target lib 'cryptography>=42'
"$P" r48_assets.py assets.json
bash r52_run.sh run
```

6. 运行脚本逐项校验冻结输入，分别运行 B 和 V。`r48_reader.py` 按文本长度排序去重合批，B 批 16、V 批 8。`r49_heads.py fit` 只访问 train，先完成开发与旧语言预测，写入[分类头及输入摘要](evidence/r52/cloud/heads.sha256)，再编码两组确认样本。各模型的损失序列、训练加全训练面板预测用时、权重摘要、全部温度损失、40 个组分数保存在 [B](evidence/r52/cloud/B-fit.json) 与 [V](evidence/r52/cloud/V-fit.json)。离线特征共用和去重仅用于批量评价，不能推算在线速度。
7. `r52_latency.py` 在同一进程常驻两个读取器。每次重新拆分，题内相同文本只编码一次，跨题不缓存。包含统一分词规划、特征、CPU 分类、预测集合、条件转交、动作合并与 CUDA 同步，不含网络、实际检索、工具执行及生成。三遍路径顺序 B/V/BV、BV/V/B、V/B/BV，题序种子 5201–5203。每遍每路径先跑 5 次，再计时 64 次。各遍首题均有记录，只有整个进程首次调用可能包含首次内核开销。每个宽度固定 16 个请求，重复三遍仍是同一批题。

8. 远端运行退出码 0。首次 SCP 与整包 SSH 长连接中断，改用定长分块回传。重组得到 5,823,777 字节，SHA-256 与远端一致，为 `b5a2d33fa13736c535628fe6605d3561d761bdf4a8fd0e48077790f2f561b881`。校验 29 个文件，含 10 份概率数组和 9 份计时。随即发出停机命令。控制面记录 09:59:56.541 启动，10:19:23.986 停机，共 1,167.445 秒。单台 g2-standard-8，原区 asia-east1-b，另设 3,150 秒自动 STOP 保护。[停机回执](evidence/r52/stopped.json)为 TERMINATED。未读取实际账单，磁盘保留可能继续计费。
9. [审计](evidence/r52/audit.json)复算 269,696 次开发和确认预测、122,880 次校准预测、576 次热请求。初次结果显示八项整题无提升，补做 F156 的逐项全知上界与同题宽度对齐，只读原始预测，不重训、不搜索、不改变门槛。审计脚本从逐题动作独立核对上界。所有事后比较单独标明。

## 设备与冷、热成本

|设备与读取器|面板|唯一文本|加载 s|第一条 ms|去重编码 s|峰值分配 GiB|最大填充长度|
|---|---|---:|---:|---:|---:|---:|---:|
|MPS B FP32|训练、开发和语言|18,250|2.879|93.13|161.64|未测|158|
|MPS B FP32|确认|6,046|4.134|211.46|58.71|未测|131|
|L4 B FP32|训练、开发和语言|18,250|18.357|542.44|48.40|1.31|158|
|L4 B FP32|确认|6,046|10.686|144.17|16.35|1.29|131|
|L4 V BF16|训练、开发和语言|18,250|4.172|965.86|359.57|1.80|305|
|L4 V BF16|确认|6,046|4.125|661.53|120.37|1.80|287|

- 各面板单进程重载，第一条为最短文本，去重计时不含它和探针对照。B 加载含原模型摘要检查和库初始化。两面板分别检查短、中、长单条和合批方向，B 最低余弦 0.99999994，V 最低 0.99997807。V 两次首条与官方 features 完整向量最大绝对差为 0。抽查不能证明每个向量都相同。
- 云端 Torch 2.8.0+cu128，NVIDIA L4 23,034 MiB，驱动 580.196.07。分类头在 CPU，Torch、OpenBLAS、MKL、OMP 设两线程。V 未安装 causal_conv1d 和 flash-linear-attention，日志显示部分内核走 PyTorch 参考实现。性能只代表该环境。公开资产合计 1,825,721,458 字节，下载体积、常驻模型和推理峰值分别统计。
- 主种子全量条件链 CPU 拟合加训练面板预测 B 0.705 s、V 0.720 s。首末各 30 次加权训练损失均值从 0.7077 降至 0.0465、从 0.7432 降至 0.0872。TTT 同口径 1.046 s、38.255 s。上述计时不含提特征和温度校准。训练损失下降没有带来可靠的组合泛化。
- 双常驻计时进程顺序加载 B 10.618 s、V 1.840 s。第一遍各路径首次请求 B 186.0、V 454.3、BV 193.6 ms，属于共享进程启动过程。累计 Torch 峰值分配 3.36 GiB，进程 RSS 高水位 3.24 GiB，不能拆作各路径独占占用。逐次原始耗时见 [cloud](evidence/r52/cloud) 的 timing 文件，[汇总](evidence/r52/latency.json)含每遍第一条、吞吐和差异。
- [设备漂移](evidence/r52/drift.json)同时包含 Torch、编码与重新拟合环境。主 B 的开发、语言及两确认组共 8,428 项动作差异 0，三路概率绝对差最大 0.00003833。其他配置中 B-chain-2-73 在开发、B-chain-2-42 在 South 各变 1 项。没有以本机结果替换云端读数。
