# 企业三路路由的开放权重决策模型对比

2026-12-12　[研究基线](https://github.com/klj890/laya-enterprise-router/tree/research-r23-20261212) · [权重明细 CSV](decision-model-weights-2026-12-12.csv) · [逐文件字节、版本和来源](evidence/decision-model-weights-2026-12-12.json) · [本项目研究结论](research-closeout-2026-12-12.md)

## 给本项目的判断

在 Apple M3 Pro 18 GB 上，建议保留 Laya 多语言版作为现有基线，首先比较 **Kev-0.8B 的 MLX 路径**和 **d3-flash 的 IQ4_XS 文本路径**。前者检验小模型能否以较低内存处理同一状态下的多问，后者检验更大的决策模型能否处理共享材料。第三个对照可选 StartLux v1 4B Q4，仅限许可范围内的研究。若部署环境已有单卡 CUDA，joey-1 的显式校准目标值得单列。无需仅为本次调研创建云服务器。

当前选择只依据资源和可检验的研究问题。尚无实验证明这些新候选在本项目超过 E3。模型卡的低时延、通用决策榜分数及置信度都无法直接推出中文知识检索召回或误触发率。

## 数据来源与比较方法

2026-12-12 从 Hugging Face 公开模型元数据读取 37 个仓库的提交版本、文件名、字节数和可用的 LFS 摘要，汇成 41 条配置或独立组件。CSV 每行链接到对应提交的文件树。摘要来自站点元数据，未下载权重核验。未调用推理服务或计费 API。公开评测结果按发布方的原条件摘录，项目历史实验另列。本文未进行新的模型推理。

按可运行的一个版本计算，模型主分片与必要决策头、适配器、外部底座分别计入一次。不同精度择一，视觉投影器单列。以 $\mathcal F$ 表示所选权重文件集合，$b_f$ 表示文件字节数。磁盘体积 $S_{\rm GB}=\sum_{f\in\mathcal F} b_f/10^9$，二进制体积 $S_{\rm GiB}=\sum_{f\in\mathcal F} b_f/2^{30}$。不含分词器、依赖、代码及缓存。常驻内存还受实际加载精度、工作区、图缓存、上下文和并行请求影响。不能把文件大小直接当作最低显存。

效率比较只在设备、后端、精度、输入、并发和统计口径相同的行内进行。延迟加速比为 $t_{\rm base}/t_{\rm new}$，吞吐倍数为 $q_{\rm new}/q_{\rm base}$。多问可共享一次预填充，每秒问题数与每秒请求数分别报告。P50、P95、首请求和服务吞吐分别保留。下列 GB 为十进制，另有原作者标明的 GiB。

## 一、主模型横向对照

|模型与出处|底座、交付权重|运行条件和接口|发布方测量及适用范围|
|---|---|---|---|
|[Laya](https://huggingface.co/convaiinnovations/laya) / [多语言版](https://huggingface.co/convaiinnovations/laya-multilingual)|ModernBERT-large 421M / mmBERT-base 322M，FP16 主体各 0.843 / 0.644 GB|编码器加决策头，CPU、GPU，本项目用 MPS。多语言版更贴合中文|同一 T4 单问 39.5 / 32.8 ms，十问总计 158.6 / 72.3 ms。英文与多语言权重按单个版本计算|
|[GLiNER2.5-Decide](https://huggingface.co/fastino/GLiNER2.5-Decide) / [multi](https://huggingface.co/fastino/GLiNER2.5-multi-Decide)|英文 DeBERTa-v3-large，官方标称 340M，FP32 1.946 GB。多语言 mDeBERTa-v3-base 287M，1.149 GB|CPU 或 GPU，gliner2 传入标签，适合动态分类和多标签|[英文版实测](https://fastino.ai/blog/gliner-2-5-decide-open-weight-decision-model)两头 15 标签、64 token、批量 1，P50 为 Xeon 48 vCPU 167.3、T4 43.6、V100 38.3 ms。多语言版见项目记录|
|[StartLux v1](https://huggingface.co/startlux-models/StartLux-Decision-v1-2B)|五档原权重 1.75–55.56 GB，Q4 0.53–16.55 GB|原生 CUDA 支持图文和多问，`/v1/systemone`。MLX、GGUF 仅文本，GGUF 需配套决策服务|同一 H200 三问 12.2–102.3 ms，细分见下表。权重 CC BY-NC 4.0|
|[joey-1](https://huggingface.co/baselabs/joey-1)|Qwen3.5-2B 后训练，BF16 5.444 GB|官方自托管路径为一张 CUDA GPU，指定容器与 OneJev 补丁，支持图文及多问共享前缀|[Baseten 服务](https://www.baseten.co/blog/decisions-for-a-penny-introducing-joey-1/)平均约 2,000 token 的生产请求，端到端 P50 20 ms。自托管显存和同条件延迟未核实|
|[Kev](https://github.com/jaredpalmer/kev)|0.8B、4B、9B、27B。前三档需另配 Qwen 底座|CUDA 或 MLX，`/v1/systemone`。官方列出小档的 Mac 实测|卡型、状态缓存与内存详见下表。多问任务可复用状态|
|[Standard One](https://standardthinking.ai/docs/standard-one/)|Ministral 3 系列 3B / 8B，合并 BF16 7.70 / 17.84 GB|[标准服务](https://huggingface.co/StandardThinking/StandardOne-8B)采用 Linux、CUDA、SGLang 与适配器，图文，`/v1/systemone`。Q4 2.15 / 5.20 GB，图像另加 0.84 / 0.86 GB|官方 v2 权重在单 H200 上 P50 22.6 / 25.8 ms。与官方 v2.2 准确率和当前 GGUF 的测量分开|
|[CLM v0.1 8B](https://huggingface.co/Contrastive-LM/CLM-v0.1-8B)|Qwen3-8B 编码器 16.382 GB 加投影头 0.076 GB，合计 16.457 GB。[Q4 编码器加原头](https://huggingface.co/czl/CLM-v0.1-8B-GGUF)合计 5.565 GB|[双编码器服务](https://github.com/Contrastive-LM/CLM)独立编码状态与动作，可缓存候选向量|[第三方整理](https://github.com/baobab-tech/decision-models-experiments/blob/main/docs/models/clm-8b.md)的 RTX 4090 向量缓存实验，新状态、3–50 个动作的服务 P50 约 28–29 ms。大量固定候选更能发挥缓存优势|
|[d3-flash](https://huggingface.co/vllm-sr/d3-flash) / [d3](https://huggingface.co/vllm-sr/d3)|Qwen3.5-9B / Qwen3.8-27B，发布权重与 readout 合计 16.79 / 52.18 GB|CPU、CUDA、ROCm 路径，支持文、图、视频，`/v1/systemone`。GGUF 需相应决策后端|同一 MI325X 单问文本热 P50 19.2 / 54.4 ms，批处理引擎 95 / 27 请求每秒，细分见下表|
|[Shisa DE-2](https://huggingface.co/shisa-ai/shisa-de-2)|Gemma 4 26B-A4B MoE，BF16 主分片 51.61 GB，[动态 FP8](https://huggingface.co/shisa-ai/shisa-de-2-FP8-dynamic) 27.17 GB|vLLM，每问一请求，取允许选项的 logprobs 归一化。激活约 3.8B 不等于只装入 3.8B 权重|单 H20-3e，冷前缀缓存，单读 P50 41 ms、均值 86 ms。复读且不确定时思考 P50 74 ms、均值 610 ms|
|[JEV-27B-VL](https://huggingface.co/autotrust/JEV-27B-VL)，现名 [AutoTrust-Decider-Pro-Vision-27B](https://huggingface.co/autotrust/AutoTrust-Decider-Pro-Vision-27B)|Qwen3.8-27B 加适配器，共约 56.01 GB|vLLM，`/v1/decide`，图文决策。官方建议单卡至少 80 GB，80 GB 卡建议先限制到 131,072 token|视觉榜 RTX PRO 6000 约 264 ms/行。B200 短文本 24 个决策约 1.4 秒，不能据此推导单请求 P50|

**许可和体积差异。** StartLux v1 作者明确要求[商业使用另行授权](https://huggingface.co/startlux-models/StartLux-Decision-v1-4B)。[joey-1](https://huggingface.co/baselabs/joey-1) 的底座为 Apache-2.0，修改部分 MIT。其余所列原始模型卡标注 Apache-2.0，量化、配套代码和依赖须分别确认。英文 GLiNER 的作者标称参数量与 [Hub 文件元数据](https://huggingface.co/api/models/fastino/GLiNER2.5-Decide?blobs=true) 的约 486.4M 个 FP32 元素存在口径差异。表中保留作者称呼和实际文件大小，未按 340M 反推体积。Shisa 卡片写 51.64 GB，按当前三份权重文件相加为 51.61 GB。

## 二、可直接比较的系列内数据

### StartLux-Decision v1

按用户指定的五档和 Decision Index 0.2.1 对齐。[原始评测](https://github.com/StartLuxLabs/StartLux-Decision/blob/main/v1/docs/results.md) · [量化与运行说明](https://github.com/StartLuxLabs/StartLux-Decision/blob/main/v1/README.md) · [三问时延表](https://huggingface.co/startlux-models/StartLux-Decision-v1-2B)。该系列另有 MoE 和 [v1.1](https://decision.startlux.com/) 分支，未混入本表。

|规模|原权重 GB|Q4_K_M GB|DI 0.2.1|其中检索与分类|H200 三问 ms|Q4 与原版答案一致率|
|---|---:|---:|---:|---:|---:|---:|
|0.8B|1.75|0.53|38.86|52.5|12.2|93.1%|
|2B|4.55|1.27|44.19|52.9|15.5|94.4%|
|4B|9.32|2.71|52.75|56.7|26.0|98.3%|
|9B|19.31|5.63|58.63|64.1|35.7|98.3%|
|27B|55.56|16.55|63.88|66.8|102.3|96.5%|

时延是在一张 H200 上 BF16 串行 HTTP 请求，同时做选择、是非、评分各一问。Q4 一致率来自 JevBench 公开 231 条，含双方都错的情况，与 DI、准确率及概率校准均不同。4B→9B 增加 5.88 个 DI 分、9.7 ms，9B→27B 增加 5.25 分、66.6 ms。若在同类高端 GPU 上强调边际代价，9B 更值得先比较。Q4 不能套用这组时延。

### d3 与 d3-flash

数据来自 [d3-flash](https://huggingface.co/vllm-sr/d3-flash) 与 [d3](https://huggingface.co/vllm-sr/d3) 模型卡。在单 MI325X 上，AutoModel 延迟是预热后一次一个请求，服务吞吐采用 vLLM Semantic Router Engine 批处理，限制 P99 低于 1 秒。

|模型|DI 0.3.2 文本|短文本 P50|32k 文本 P50|单图 P50|10 秒视频 P50|单问文本服务吞吐|
|---|---:|---:|---:|---:|---:|---:|
|d3-flash|55.8|19.2 ms|1.39 s|166 ms|371 ms|95 请求/秒|
|d3|66.3|54.4 ms|4.23 s|290 ms|500 ms|27 请求/秒|

flash 短文本单次约快 2.83 倍，批处理吞吐约为 3.52 倍。代价是该版文本指数低 10.5 分。DI 0.3.2 与上表 0.2.1 不可混排。两者长输入均达到秒级，不能直接套用到本项目的 60 ms 短请求热 P95。

[ggml-org flash Q4](https://huggingface.co/ggml-org/vllm-d3-flash-GGUF/tree/main) 6.60 GB，[d3 Q4](https://huggingface.co/ggml-org/vllm-d3-GGUF/tree/main) 19.40 GB，图片另配约 0.62–0.93 GB 的投影器。[TurinTech flash IQ4_XS](https://huggingface.co/turintech/d3-flash-Artemis-GGUF) 为 4.87 GB。发布者在 RTX 5090 单槽测到文本峰值 6.1 GiB，图像 8.3 GiB。由此建议 8 GB 卡先限文本短输入，图像从 12 GB 级起验证。该建议属于容量规划。其公开测试参与了量化文件选择，不能把该测试集上的增益当作独立泛化证据。

### Kev 家族

[上游项目](https://github.com/jaredpalmer/kev)提供 Apple Silicon 的 MLX 路径。下载体积计入对应原版底座；27B 已包含模型分片。下面的短状态测量为六问新状态模型耗时，不含 HTTP。吞吐列采用 64 客户端。

|模型|完整权重 GB|发布方常驻 GPU GB|GPU|模型时间|请求/秒|
|---|---:|---:|---|---|---:|
|[0.8B](https://huggingface.co/jaredpalmer/kev-0.8b)|1.79|3.8|L4|22.7 ms|62.8|
|[4B](https://huggingface.co/jaredpalmer/kev-4b)|9.46|14.3|H100|18.1 ms|100.8|
|[9B](https://huggingface.co/jaredpalmer/kev-9b)|19.49|21.9|H100|24.0 ms|79.5|
|[27B](https://huggingface.co/jaredpalmer/kev-27b)|51.26|65.5|H200|64k 状态新输入 9.4 s，缓存 733 ms|36.4|

仅 4B、9B 两行的短状态时间可直接比较。27B 的吞吐与 64k 长输入时间是不同测量。27B 在 64k 输入峰值达 87.1 GB，80 GB 卡使用时要缩短上下文。前三档在模型卡的有效长度验证为 8,192 token。能完成更长输入的前向计算，不保证准确性。

## 三、与本项目直接相关的对照

[11 月 29 日评估](validation-implementation-2026-11-29.md)在相同冻结中文合成验证和长任务投影上比较了 GLiNER 多语言版与历史 E3。两者监督方式、运行硬件不同。E3 是已微调候选，当前默认仍为 run-3。[GLiNER 原始记录](evidence/gliner-external-baseline-development-2026-11-29.json)保存版本、环境及时间。

|实测配置|短请求|长子项|长整题|2、4、8 项整题|
|---|---:|---:|---:|---|
|GLiNER multi 零样本，仅动作名称|54/240|41/370|3/80|2/27、1/27、0/26|
|GLiNER multi 零样本，中文短描述|71/240|100/370|7/80|6/27、1/27、0/26|
|Laya E3 seed73 监督训练，原始动作|211/240|224/370|19/80|11/27、4/27、4/26|

中文短描述让 GLiNER 总正确数提高，但该配置需检索项仅答对 **0/80**。这是保留分类召回指标的直接理由。GLiNER 当时 CPU FP32，加载 5.69 秒，首次短推理 102 ms。批量 8 的短请求热批次 P95 分别 342 和 448 ms。未经同机同负载测试，不能据此衡量两种架构的相对速度。

本项目 run-3 权重文件实测 1.288 GB。[历史性能矩阵](evidence/route-performance-matrix-development-2026-11-29.json)中 MPS FP32 加载 4.46 秒、首次分类 255 ms，预热后单客户端短请求及 2、4、8 项 P95 为 38.9、81.5、157.1、307.8 ms，8 客户端的 8 项 P95 达 2,253 ms。数据来自历史基线，未对新模型复测。

## 四、适用条件和可复用方法

- **CPU、端侧与本机**　Laya 多语言版保留为小型监督基线，GLiNER multi 保留为零样本负对照。优先评 Kev-0.8B，另试 d3-flash IQ4_XS 的文本决策接口。两条路径均需要在现有 Mac 上验证后端和概率输出。18 GB 统一内存还要容纳系统，d3 27B 的 Q4 文件本身就已超过该容量。
- **单张 16–24 GB GPU**　Kev-4B 和 joey-1 值得优先测试。Kev-9B 已有 21.9 GB 常驻证据，长输入需要额外余量。d3-flash 原生权重 16.79 GB，在 24 GB 卡上应先测短上下文、单并发。不能承诺 24 GB 对长文足够。
- **更大 GPU**　仅在要比较高容量上限、视觉决策或条件思考时加入 d3 27B、JEV 或 Shisa。若只能放下量化版，单列精度、峰值和相对原版的决策翻转。Shisa FP8 权重已超过 24 GB。
- **研究方法**　joey-1 使用交叉熵与 Brier 项，权重 1。可将其作为新的拟合对照，保留原本的请求等权及三动作顺序。对三分类，$B=N^{-1}\sum_i\sum_k(p_{ik}-\mathbf1[y_i=k])^2$。此处给出一种记录规范，未复现 joey-1 的训练实现。模型不确定与缺少用户条件应分开，不能把拒答直接映射为 clarify。CLM 可作为缓存候选的排序对照，先验证分数校准，避免将排序相似度当作三类可信概率。

后续公平测试须区分零样本、相同监督量和旧模型三条路径。固定 retrieve、skip、clarify，skip 保留直接处理及实时工具。未支持、截断、超时和解析失败均需入账。原短、长请求 2/4/8 桶、自由对话切换和稳定双对、共享证据双留、规则四格分别报告。每种配置单记加载、首请求、热 P50/P95/P99、并发、吞吐与峰值内存。保留训练分区与既有失败，未使用测试或挑战分区进行筛选。
