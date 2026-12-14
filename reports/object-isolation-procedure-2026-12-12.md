# 第 26 轮　实验过程和复现

[事前方案 F78–F80](../docs/plans/2026-12-12-object-isolation.md) · [结果与限制](object-isolation-2026-12-12.md) · [全部表格](object-isolation-tables-2026-12-12.md) · [原始证据](evidence/object-isolation-2026-12-12)

## 资料、时间顺序与盲化范围

本轮从第 25 轮工作区继续。曾读过前轮开发得分和错误。未新增训练题、改标、舍弃难例、读封存文件或修改上线逻辑。与第 25 轮使用同一组合成资料，不能称为新的独立盲测。本轮的时间为 2026-12-12 新加坡时间，原始服务器记录为 UTC。

1. 先核验[第 25 轮清单](evidence/decision-diagnostics-2026-12-12/manifest.json)中全部 31 个摘要及相关第 24 轮输入。登记后生成 432 行的本地映射。N 的 8 个家族各 8 条，C 的 8 个家族各 4 条，独立长的 24 个家族各 3 道原请求，拆成 336 个已投影子项。独立长不以焦点标签决定路径。原有项目拆分、候选名称和分段边界仍是外部提供的条件。
2. [构造程序](../scripts/build_object_isolation.py)用上一轮的任务文字定位后缀，剩余用户内容按原换行拆分。每段先单独判断是否说明本次对象选择或尚未选定。每行有 2–4 段。以段序号为二进制位，保留段的位为 1。空集只出现任务，全集须等于原始状态。枚举所有子集、原始规则问题及筛段问题，按状态与含选项顺序的问题完全相同去重，以种子 2601 打散，共 3,768 次。该枚举仅方便离线对照。线上无需也不应搜索全部子集。
3. 实际评分只使用筛段预测所指定的唯一子集。N 中“已知受理段”和“只读规则”均借用了原始语句的来源角色，不能视作可部署筛段能力。另设同一段出现两个候选名的格式对照。C 和独立长中的选择与规则有时同段，程序不手动剥离。首阶段不读其他段，之后的规则或材料判断仍看完整输入。筛段、选择和规则问法各自同步反转选项。三路业务动作顺序始终保持不变。第三方模型不接收预期输出、角色标记、焦点位置和本地映射。
4. 用户授权重启上轮单台 L4，20 分钟、计算费 0.50 美元上限，停机保留盘。设置云端自动 STOP 为 16 分钟，核验原机标识、卡数、磁盘和状态。19:45:30 启动。初次 SSH 连接过早关闭，未传入压缩包，解包遇缺文件即停止。重试成功后核对输入、引擎和权重摘要。[运行记录](evidence/object-isolation-2026-12-12/r26/run.json)从预检后的 19:46:54 开始。上传包仅含 `requests26.json` 和 [run_object_isolation.py](../scripts/run_object_isolation.py)。继续使用原盘上的第 24 轮环境与 d3-flash Artemis IQ4_XS。单槽、单问，回环 HTTP，4096 上下文。5 次预热，1 个服务进程，定期检查 12 GiB 采样上限和 680 秒程序守卫。预检读盘与硬件初始化分开。
5. [本地评分](../scripts/audit_object_isolation.py)检查逐行概率、最大项和顺序，用服务日志核对 CUDA 层、缓存和截断，再与第 25 轮同输入同问题的预测对照。N 中 16 对只改变规则归属。C 和独立长另列原始三分类、完整两问和仅任务对照，保留全部锚点错误。按 F80 求串行投影，逐段筛选的每次调用都计入，每个逻辑请求均独立计费时长。实际物理去重耗时不代替逻辑时延。按需耗时只算到当前动作已确定为止，未实现动态服务，未计拆分、调度或其他推理开销。

## 本地共享计算

- 在宿主机确认 Apple M3 Pro MPS 可用。Python 3.13.2、Torch 2.11.0、本地 Text2Vec 中文 BERT 权重摘要 `0c855515479137398ce4ea985628548d4e8ed8c5764656dac966d6a24f39e721`，权重文件 409,098,104 字节。冻结编码，MPS FP32，掩码均值池化后 L2 归一为 768 维。CPU FP64 求解两条类均衡岭回归，训练内容分别为旧 N 训练 8 个家族 64 行，开发使用另外 8 个家族 64 行。训练和开发家族不交叉。选择指令和现行规定的段监督来自训练端原有来源角色。未移用开发失误作新样本。
- 对每一候选分别标记目标、对照。整段训练为 128 行，选择正例 56、规则正例 80。分段只编码出现相应名称的原段落，256 行含 52 个不同输入，选择正例 56、规则正例 80。原本重复出现的行保留对应权重，未当作独立家族。没有候选出现时该候选取负，无唯一正候选则澄清。该分类器仅适用于已有两候选的 N 面板。
- [本地脚本](../scripts/local_object_heads.py)在两个干净进程按相反方法顺序各跑一次，统一单请求。每个方法 5 次预热含首次，64 次热调用不设跨请求缓存，包含标记、分词、编码、拷回 CPU、读出和动作选择。每次以模型前向钩子确认次数。整段 full 输入两条序列。分段 shared 一次传 3–5 条短序列，separate 重复完全相同编码两次，hybrid 合并 5–7 条，用分段选择和整段规则。共享与重复要求每个分数相同。各方法第一条的耗时发生在拟合之后。载入 1.354 / 0.845 秒，单个目标标记探测首次编码 0.757 / 0.107 秒，拟合两套读出含训练编码 1.124 / 0.998 秒。
- 初始 P95 波动较大，追加[配对计时](../scripts/time_object_heads.py)，不改变模型或分界。3 次打乱，种子 2602、2603、2604。各次 64 个相同请求一对一交替先后顺序，各 32 条先共享和先重复。每次都核实分数完全一致。该计时属于事后诊断，原有两次 P95 仍保留，不将重复计时当成新质量样本。

## 复算

项目根目录使用下列命令。仅重建数据、重算已有输出，无需再开云端实例。完整复跑本地两进程需宿主 MPS 和相同本地快照，分别以 `scripts/local_object_heads.py --output 新文件` 及加 `--reverse` 启动。后续配对计时用 `scripts/time_object_heads.py 新文件`。云端已有原环境时运行 `.venv/bin/python run_object_isolation.py requests26.json r26`，保留服务日志改名 `server.txt`。本次授权在停机后结束。

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
p=.venv/bin/python
g=reports/evidence/object-isolation-2026-12-12
out=$(mktemp -d)
"$p" scripts/build_object_isolation.py "$out/input"
for n in requests26 local-map design; do cmp "$g/$n.json" "$out/input/$n.json"; done
"$p" scripts/audit_object_isolation.py "$g" --output "$out/results.json"
cmp "$g/results.json" "$out/results.json"
"$p" scripts/rank_object_segments.py "$g" "$out/ranking.json"
cmp "$g/ranking.json" "$out/ranking.json"
"$p" scripts/tabulate_object_isolation.py "$g" "$out/tables.md"
cmp reports/object-isolation-tables-2026-12-12.md "$out/tables.md"
"$p" scripts/export_object_equations.py "$out/equations.tex"
cmp reports/mathematical-methods-r26.tex "$out/equations.tex"
"$p" scripts/verify_research_development.py --output "$out/checks.json"
```

## 核验结果与收尾

- [单卡运行](evidence/object-isolation-2026-12-12/r26)使用 L4，驱动 580.196.07，33/33 层卸载至 CUDA。读取 3,257 个显存采样点，峰值 5,374 MiB。加载 5.031 秒，首次预热 133.67 ms。热调用 3,768 次，共 319.367 秒，混合问题 P50、P95、P99 分别为 83.28、96.96、100.33 ms。每秒 11.80 次。单次问题不等于一次完整分步请求。计入启动和收尾的程序记录为 326.489 秒，于 19:52:20 结束。
- 服务日志中的 3,773 次调用均可对账，无截断或提示缓存复用。与上一轮同序同输入的 800 次重复问题，选择改变 0，概率最大绝对差 0。返回压缩包与本地接收件 SHA-256 均为 `bf2208f28b45579f8eb8f92d3807abe0da341cf49329daf74bfd239c410bf894`。清单收录解压后的内容，不含模型权重。
- 云端时间戳为 19:45:30.232 到 19:53:44.172，新加坡时间。[实例已停机](evidence/object-isolation-2026-12-12/stopped.json)，[100 GB 平衡磁盘已保留](evidence/object-isolation-2026-12-12/disk.json)，配置仍为 960 秒自动停机。按[台湾区 Linux 按需参考价](https://instances.usage.ai/gcp/compute/region/asia-east1)，计算费估计 $0.9884\times493.940/3600\approx0.136$ 美元。低于本次 20 分钟、0.50 美元上限。未查账单，未计存储、IP、网络、优惠和税费。
- 发现筛段几乎全空后追加[相对排序分析](../docs/plans/2026-12-12-object-isolation-ranking.md)。[复算程序](../scripts/rank_object_segments.py)仅使用已保存的每段概率与对应子集选择预测。[逐条结果](evidence/object-isolation-2026-12-12/ranking.json)保留索引、分数、实际选择位、参考位置、对象和动作。保留 8 条未选择的负例。
- [首次开发验证](evidence/object-isolation-2026-12-12/checks-initial.json)通过 428 项。增加云端回放和排序检查后，[最终开发验证](evidence/object-isolation-2026-12-12/checks.json)发现 457 项，排除直接读取封存分区的 27 项，430 项均通过，文件访问拦截记录为空。重新构造的请求、映射、设计摘要、主分析、排序结果、分项表、LaTeX 均逐字节一致。未进行论文版面编译。
