# R103–112 实验过程与复算

2026-12-13，新加坡时间。只用合成开发数据，未调用远端。先看[预登记](../docs/plans/r103-r112-unified.md)、[格式诊断补记](../docs/plans/r108-format.md)、[实验报告](r103-r112-unified.md)和[表格](r112-tables.md)。原始文件在 [r112](evidence/r112/)，权重在本机 checkpoints，不发布。统计和排序可直接用逐项分数复查。

## 运行记录

1. **R103。** 检查本地 MPS、三个旧版和五个新头的存档。E3 本地原目录缺权重，重走原脚本，严格验 run-3、V3 短训练及验证的 SHA。12:33:55 启动 E1，12:39:53 验证并启动 E3，12:47:26 完成重载核验。原料和输出见 [环境](evidence/r112/environment.txt)、[输入](evidence/r112/inputs.sha256)、[权重](evidence/r112/checkpoints.sha256)、[启动日志](evidence/r112/rebuild.txt)。旧存档见 [11 月 29 日](evidence/e3-mps-rebuild-2026-11-29/)。系统、Torch、Laya 版本一致，训练源码哈希变了，当前版增加可选的请求分组，运行时增加产物哈希函数。本次未开分组。E1 第一轮验证 NLL 0.8206573129，旧值 0.8206571937。差异从很早已存在，现有证据不足以归因到某一算子或并行负载。
2. **训练。** Apple M3 Pro，macOS 27.2.1，Python 3.13.2，PyTorch 2.11.0，Laya 0.3.21，MPS FP32。训练 1,200，验证 240，每批 4，累积 4，最多 12 轮，每轮 75 步，早停耐心 3，学习率 0.00005，梯度范数裁剪 1，输入和选项上限 256/128。E1 seed42 只调头部 14,770,945 参数，450 步，最佳第 3 轮，用时 341.70 秒。E3 seed73 从本次 E1 开始，额外解冻末层，共 19,785,985 参数。执行 375 步，最佳第 2 轮，验证 NLL 0.684258，单独重载确认 189/240，用时 429.57 秒。历史 E3 为 900 步、最佳第 9 轮、NLL 0.447097、211/240。本次候选不能加载为部署策略。见 [E1 每步](evidence/r112/e1-v3-seed42-rebuild.train.txt)、[E3 每步](evidence/r112/e3-v3-seed73-rebuild.train.txt)、[E3 每轮](evidence/r112/e3-v3-seed73-rebuild-training-metadata.json)、[核验](evidence/r112/e3-v3-seed73-rebuild-verification.json)。负载有重叠，这里的训练时间只作记账。
3. **R104–105。** 两名 AI 作者各自撰写，未见模型输出。Clay 覆盖陶艺、字幕、天文馆、运动会，Reed 覆盖样书、花卉、灯光和冷链。每个对象按一个家族入同一开发分区。独立 AI 仅见随机编号、历史、问句。首包时 Reed 未定稿，保存 [draft](evidence/r112/draft.json.gz)，更新 65 个主输入和 56 个派生压力输入，复核 65 条、校验新旧顺序。720 条无标签冲突，10 条有边界解释，涉及 9 族。原标签全保留。压力题为固定规则派生，无独立盲判。[盲判理由](evidence/r112/blind.json) · [复核](evidence/r112/review.json) · [去重范围](evidence/r112/inventory.json)。查重对问题和历史分别使用 NFKC、大小写折叠并保留字母数字。新面板 1,104 个问答状态无重复，与清单中既有原文问句无精确重合。长训练核对整段原文，不能排除子句或语义重合。领域与作者绑定，不能独立估计二者的效应。
4. **R106。** 旧 Fit 家族每类任务各 48 族，每族两对训练语句，一对同族口语诊断。两类任务分别拟合，严格保持标签和问题不变。新增 512 维仅编码末行，按含重复的字符 1–3 元组累计，CRC32 取模，L2 归一化。代入 F211–212，CPU float64 求解。新家族从未用于训练。二元探针事先知道任务类型，不能拼装成可部署路由。[完整分数](evidence/r112/history.json)。
5. **R107–109。** 混合读出用 run-3 生成 1,200 条短项和 930 条长任务投影向量，1,400 请求等权，掩码均值后单位化，CPU FP64 解岭回归，保存线性矩阵和截距并以原闭包核对。特征重建 42.90 秒，含求解和校验 47.91 秒。[混合读出](evidence/r112/mixed.json)。其余五头按 [锁定清单](evidence/r112/design.json) 走既有特征及网络，冻结原编码器，只编码末问，历史用 CPU 词面特征。R62 用 full，R72 用 new，R82 用 inter-bind，R92 和 R102 用 scope 及独立条件头。使用主环境 Laya，只在路径尾附加 R47 的依赖目录以导入历史脚本引用的 vegaml。原版与 E3 将完整历史交给模型，混合读出编码完整历史。结构能力本身是比较因素。共同入口无历史则单用户，有历史则两条用户消息。原生头按原 schema 输入，编码函数要求 label，固定传首类占位且不作为前向输入。分数文件 npy 对旧三臂为原始 logits 或岭分数，对新头为四列概率。旧版批量每批 4，其余 16，无截断。计分推理与 E3 训练有重叠，其批量速度不能用于排名。格式诊断在看到低分后追加，单独留档。
6. **R110。** E3 训练和所有主推理结束后才测时。独立计时进程中重载每一臂，同一组 144 请求按种子 11000–11002 打乱。三轮为顺序、逆序、轮转四位。每次载入后单独计第一题，再预热六题，整组热测。每臂 432 次，八臂共 3,456 次。每次都走结构规划、分词、一次单题或批量编码、读出、聚合及 MPS 同步，无跨请求向量或特征缓存。取检索优先、其次澄清、最后跳过作计时聚合。CPU 读出栏对新头包含词面计算与分类，对旧头从模型返回后开始，不能相减估出纯 GPU 时间。载入包含部分文件哈希核验，首请求可能复用系统缓存，均与热请求分列。耗时含 Python 调用，不含服务、并发排队和网络。按热请求总数除以串行总时间算吞吐。单题在各家族 15 个主项中按族序号及加 7 轮换。多任务来自既有 R102 开发时延组，只计时。
7. **R111–112。** 不经过模型，从原始列重新推导动作、混淆矩阵、宏平均与分位数，并复核输入碰撞。正式比较固定主标签，子组分析、压力题、错误交集及性能前沿仅作描述。完整测试清单见 [开发检查](evidence/r112/checks.json)。使用保留分区文件访问审计，运行 560 项，排除 27 项，无违规打开。宏召回的 28 对采用同一批随机符号，按家族配对，双侧检验的解释依赖可交换性。区间按领域内整族有放回抽取，仅刻画给定来源和领域的家族抽样变动，不含训练随机性、作者或领域再抽样。未校正区间与调整后检验可有不同结论。

## 复算命令

在仓库根目录执行。只读校验命令如下。

```sh
export PYTHONPATH="$PWD/src:$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2
p="$PWD/.venv/bin/python"
"$p" scripts/verify_unified_cycle.py
"$p" -m unittest discover -s tests -p 'test_unified_cycle.py'
```

以下写结果的操作仅用于独立工作副本，保留已归档的 design、lock、draft、作者原稿及 blind 文件。已封存工作区无需重新运行。统计重放只需最后四个脚本和已存分数、时间记录。完整离线重建需要本地 run-3、五头 npz、R47 隔离依赖和可用 MPS。脚本从自身路径定位项目。确保重建的两个目标目录为空。训练与计分可顺序执行，避免并行负载，数值结果可能不同。

```sh
mkdir -p checkpoints/r112/rebuild checkpoints/r112/e3meta
bash scripts/rebuild_e3_candidates.sh "$PWD/checkpoints/r112/rebuild" "$PWD/checkpoints/r112/e3meta"
"$p" scripts/r103_unified.py prepare
"$p" scripts/r103_unified.py inventory
"$p" scripts/r103_unified.py lock
"$p" scripts/r106_history.py
(
  cd checkpoints/r112
  for arm in fit run3 mix R62 R72 R82 R92 R102 E3
  do
    "$p" ../../scripts/r107_models.py "$arm" || exit 1
  done
  "$p" ../../scripts/r108_format.py
  "$p" ../../scripts/r110_time.py
)
"$p" scripts/r109_compare.py
"$p" scripts/r111_errors.py
"$p" scripts/r111_replay.py
"$p" scripts/r112_tables.py
```

归档清单校验结果文件和研究脚本。权重哈希与过程记录分开保留，不将本地大文件计入归档。备份的 train.txt 与 e3meta 由本轮运行时复制，重建时需重新保存到独立副本，不能拿本次的重载记录标注另一次训练。
