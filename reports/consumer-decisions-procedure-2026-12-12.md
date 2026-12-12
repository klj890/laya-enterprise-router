# 第 24 轮　实验过程与复现说明

[评分前登记](../docs/plans/2026-12-12-consumer-decisions.md) · [研究报告](consumer-decisions-2026-12-12.md) · [逐次数据表](consumer-decisions-tables-2026-12-12.md) · [证据目录](evidence/consumer-decisions-2026-12-12)

## 数据与版本

- 代码基线 `research-r23-20261212` 指向 `fe0bb49f6d1a18cd3e8cb8cefd7cbf17cb4034de`。第 24 轮新增研究脚本，保留原模型、项目运行时代码、温度、标签与数据划分。只使用旧合成开发输入。第 21 轮的开发面板与第 23 轮的 C、N 开发组都已经看过，禁止视作新盲测。
- [构造脚本](../scripts/consumer_panel.py)从原始开发行核验身份和分区，归档计划、脚本、schema、新旧输入摘要与支持量。短请求 80 个家族各 3 条，原长 80 题 370 子项，绑定 32 家族覆盖 128 个同背景三联，真实感自由对话为合成的 32 对。独立长 24 个家族，每个家族三道题，含 72 个焦点与 264 个锚点。直接长 6 题 28 子项。C、N 各 8 个家族，共 32 和 64 条。长任务使用已有拆分与投影，未经模型自行拆分。编号、租户和模板等线索仍可被利用。
- `inputs.json` 每行只含 index、state。state 是同一项目序列化字符串，用 SHA-256 固定。评分的 `local-labels.json` 只留本地。输入没有 gold 字段。用户材料自身可能提供答案，恰好用于检验材料充分性。Laya 编码器的占位类别固定为第一个动作，推理只传模型输入张量。没有将标签加入提示。
- `SHA256SUMS` 对应初始上传包。只含无标签输入、schema、推理及下载脚本、最小运行模块、Kev 许可和文件清单。`laya.sha256` 对应 run-3 的六个文件，权重及配置、分词器与编码器配置。压缩流大小 786,280,458 字节，24 片传输，`chunks.sha256` 仅用于本次传输完整性。重新打包时应以解包后六个文件的摘要为准。
- [公开文件固定清单](evidence/consumer-decisions-2026-12-12/files.json)与[获取记录](evidence/consumer-decisions-2026-12-12/fetch.txt)覆盖 15 个文件。逐文件校验字节数，大文件核 SHA-256，Git 普通文件核 blob SHA-1。底座为 [Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/tree/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68)，[Kev 适配器和决策头](https://huggingface.co/jaredpalmer/kev-0.8b/tree/bf75a6a8848ea6960ff2ed108d9ed44c2941174f)，[Kev 代码](https://github.com/jaredpalmer/kev/tree/799b730ac52de0933323fadb5174f7e639e52242)仅使用 `kev/{api,model,checkpoint}.py` 和空初始化模块。d3-flash 取 [Artemis 第三方量化](https://huggingface.co/turintech/d3-flash-Artemis-GGUF)，文本推理只用 IQ4_XS 一个 GGUF 文件。[llama.cpp b11609](https://github.com/ggml-org/llama.cpp/releases/tag/b11609) 使用 Ubuntu x64 CUDA 12.8 二进制和配套 cudart。没有调用外部推理接口。
- 云端 L4 由用户授权，按 8、12 GiB 两条参考线筛选。L4 是数据中心 GPU，此次实验不构成实际消费卡、CPU 或不同量化后端的验收。未人为限制 CUDA 地址空间，100 ms 全卡显存采样可能漏掉短峰。脚本每次推理后检查近期样本，出现连续超限或 OOM 中止。仅运行一个模型进程，单条请求，单客户端。主机网络传输和解包不纳入热调用，运行时存在权重上传的后台网络活动，未做整机性能隔离。

## 顺序与异常记录

时间采用 2026-12-12 新加坡时间，原始运行文件为 UTC。详细起止时间、首五次输出、概率和时长在每个目录的 `run.json`，热调用在 `predictions.jsonl`，GPU 样本在 `gpu.csv`。A 为首个完整运行，B 为新进程复测，禁止从中挑最好值。

1. 本机 Apple M3 Pro 18 GB，宿主机确认 MPS，Python 3.13.2、Torch 2.11.0，run-3 FP32 两次。上传前先完成输入登记并验证没有评分字段。本地拉取其他权重速度慢，按用户建议中止，转为在 Google Cloud 内直接下载。未用残缺文件推理。
2. 初始全局 GPU 配额为 0，获授权启用 Cloud Quotas 与申请调至 1，核实生效后创建。us-central1-a、b、c，us-west1-a、us-east1-c 先后报告资源不足。18:40:58 在 asia-east1-b 启动唯一一台 g2-standard-8，1 张 L4、8 vCPU、32 GB 系统内存、100 GB pd-balanced 保留盘。指定 6,600 秒后 STOP，不自动重启，无附带服务账号。驱动 580.196.07，初始显存 0/23034 MiB。只使用实例 SSH 密钥登录。安装 python3-venv 后在用户目录单独建环境，见[设备](evidence/consumer-decisions-2026-12-12/hardware.txt)和[依赖](evidence/consumer-decisions-2026-12-12/environment.txt)。
3. 上传从单流改为分片并行，已完成的前四片保留。下载、校验、建环境与上传并行，推理串行。云端为兼容 Kev 的 Torch 版本范围选用 Python 3.13.18、Torch 2.8.0+cu128、Transformers 5.17.0、PEFT 0.21.0、Laya 0.3.21。Kev 使用原版 BF16 底座、合并 LoRA，保留适配器温度 2.3510958。禁用 fused 与 CUDA graphs。因没有 causal_conv1d 和 flash-linear-attention，两个算子走参考实现，见[原日志](evidence/consumer-decisions-2026-12-12/kev-l4.txt)。本次不能用于估算这些优化后的延迟。
4. Kev A 完成后，d3 首次启动在就绪后因默认日志等级 3 缺少 CUDA0 证据中止。保留[零条输出的失败运行](evidence/consumer-decisions-2026-12-12/attempts/flash-l4/run.json)和[日志](evidence/consumer-decisions-2026-12-12/attempts/flash-l4/server.txt)。其后 gcloud 控制面查询两次 TLS EOF，使用同一实例、已记录的主机指纹和严格主机校验继续。仅设置 `LLAMA_ARG_LOG_VERBOSITY=4`，重新核实 33/33 层 GPU 卸载。没有调整提示、权重或判分。顺序为 d3 A、Kev B、d3 B，随后执行 run-3 的云端两次。
5. d3 只监听回环地址，单槽、上下文 4096，禁 RAM 缓存，服务进程在每轮结束后关闭。不能从请求中的 `cache_prompt=false` 推断服务一定遵守。按[固定版本源码](https://github.com/ggml-org/llama.cpp/blob/b11609/tools/server/server-context.cpp)及逐次日志核实。每轮要求 1,523 次释放记录与 1,523 次缓存记录，含预热。逐行匹配输入 token 数、截断为 0、复用 token 数为 0。由[表格脚本](../scripts/tabulate_consumer_decisions.py)强制检查。
6. 主评价沿用原计划。事后增补配对区间、绑定三联、独立长焦点错误分解和三候选 F29 理想上界。进行这些补充时已看到部分得分，不能当作独立验证。没有用任何一行错误改写模板、重新训练或选阈值。

## 可复核命令

以下评分全在项目根目录本地执行，不需要 GPU，输出写到新目录。以下命令只读既有输入和预测。`compare_consumer_decisions.py` 会重算并比对所有归档评分。

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
p=.venv/bin/python
e=reports/evidence/consumer-decisions-2026-12-12
out=$(mktemp -d)
"$p" scripts/consumer_panel.py --out "$out/panel"
cmp "$e/inputs.json" "$out/panel/inputs.json"
cmp "$e/local-labels.json" "$out/panel/local-labels.json"
for name in laya-mps laya-l4 kev-l4 flash-l4; do
  for run in "$name" "$name-repeat"; do
    "$p" scripts/audit_consumer_decisions.py "$e/$run" --output "$out/$run-audit.json"
    cmp "$e/$run-audit.json" "$out/$run-audit.json"
  done
done
"$p" scripts/compare_consumer_decisions.py "$e" --output "$out/comparison.json"
cmp "$e/comparison.json" "$out/comparison.json"
"$p" scripts/consumer_oracle.py "$e" --output "$out/oracle.json"
cmp "$e/oracle.json" "$out/oracle.json"
"$p" scripts/tabulate_consumer_decisions.py "$e" --output "$out/tables.md"
cmp reports/consumer-decisions-tables-2026-12-12.md "$out/tables.md"
"$p" scripts/export_research_equations.py --through 24 --output "$out/equations.tex"
cmp reports/mathematical-methods-r24.tex "$out/equations.tex"
```

需要重做推理时，先在具备相同硬件的隔离目录还原上述固定依赖、公开代码和最小输入包。用 `python3 fetch_consumer_assets.py` 获取并校验固定文件，两个压缩包各去除首层目录解到 `engine/bin`。在 `$HF_HOME/hub/models--Qwen--Qwen3.5-0.8B-Base/snapshots/` 下将对应的完整底座提交号链接到 `$PWD/base`。各次运行使用新输出目录，失败的同名目录先归档。保留 d3 的 `server.log` 为 `server.txt`。以下为三种调用，按前述顺序串行各做两次。

```bash
export PYTHONPATH=src HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LD_LIBRARY_PATH="$PWD/engine/bin:$LD_LIBRARY_PATH" LLAMA_ARG_LOG_VERBOSITY=4
sha256sum -c SHA256SUMS
sha256sum -c laya.sha256
p=.venv/bin/python
"$p" run_consumer_decisions.py --inputs inputs.json --model kev --device cuda --weights adapter --base base --out kev-l4
"$p" run_consumer_decisions.py --inputs inputs.json --model flash --device cuda --weights flash/d3-flash-Artemis-IQ4_XS.gguf --server engine/bin/llama-server --out flash-l4
"$p" run_consumer_decisions.py --inputs inputs.json --model laya --device cuda --weights checkpoints/run-3 --out laya-l4
```

本机基线在仓库根目录使用 `PYTHONPATH=src .venv/bin/python scripts/run_consumer_decisions.py --model laya --weights checkpoints/run-3 --inputs reports/evidence/consumer-decisions-2026-12-12/inputs.json --device mps --out 新目录`。载入计时前已经做摘要校验，文件页缓存可能热。首次调用计时不含加载与导入，四次额外预热不进入分位数。运行秒数从预检后开始，含导入、加载、五次预热、1,518 次热调用、写盘和进程清理。

## 完成记录与云端费用口径

|配置|首轮起止，新加坡时间|复测起止，新加坡时间|
|---|---|---|
|Laya MPS|18:33:04–18:34:16|18:35:21–18:36:32|
|Kev L4|18:45:57–18:49:11|18:55:01–18:58:13|
|d3 L4|18:52:01–18:54:56|18:58:28–19:01:25|
|Laya L4|19:06:36–19:07:18|19:07:22–19:08:04|

- 四批结果分别在远端生成压缩包，在本机对比 SHA-256 后提取。另存[44 项传输校验](evidence/consumer-decisions-2026-12-12/transfer.txt)。原始日志扩展名由 .log 改为 .txt，保留内容。云端解包工具忽略 macOS 来源属性，文件内容全部匹配。远程 SSH 出现连接中断时只复核未完成的传输或状态，未重复运行成功的试次。
- [停机回读](evidence/consumer-decisions-2026-12-12/stopped.json)显示 18:40:58.189 开机，19:09:25.150 停机，间隔 1,706.961 秒。唯一一台实例状态 TERMINATED。[100 GB 平衡永久性磁盘](evidence/consumer-decisions-2026-12-12/disk.json)为 READY，按授权保留，含验证文件和模型，仍产生存储费。没有更改默认模型或发布服务。
- 按[台湾区 Linux 按需参考价](https://instances.usage.ai/gcp/compute/region/asia-east1)估算，计算费为 $0.9884\times1706.961/3600\approx0.469$ 美元，低于授权的 4 美元。非账单实付数，未计存储、网络、IP、税费或优惠。[Google Cloud 磁盘计价](https://cloud.google.com/compute/disks-image-pricing)另计。全球 GPU 配额保留为 1。
- 本机按原来源重建输入和标签，按字节比对成功。8 份评分、配对结果、事后上界、表格和 LaTeX 源码均已重算并逐字节对照。新增检查前 [410 项](evidence/consumer-decisions-2026-12-12/checks-initial.json)，新增上界与缓存校验后 [412 项](evidence/consumer-decisions-2026-12-12/checks.json)均通过。共发现 439 项，排除直接读取保留分区的 27 项，文件访问审计无阻断。
