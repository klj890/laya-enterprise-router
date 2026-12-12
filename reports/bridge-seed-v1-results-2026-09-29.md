# bridge-seed-v1 4B/9B 结果

日期：2026-09-29  
状态：4B和门禁授权的9B non-thinking均已完成；互补性不足，停止进入路由训练

## 执行范围

- 数据：60条AI合成bridge开发任务，train40 / validation20；
- 硬件：单张NVIDIA A100 PCIe 40GB；
- runtime：Python 3.12.4、PyTorch 2.6.0+cu124、CUDA 12.4、Transformers 5.17.0；
- 精度：BF16；模式：non-thinking；
- 生成：temperature 0.7、top_p 0.8、top_k 20、max_new_tokens 128；
- 每候选重复1次、重试0、付费API调用0；
- 模型均使用本地固定Hugging Face snapshot。

4B完成后严格命中预注册扩模门禁：49/60通过，9个语义错误横跨3个领域，因此才创建独立9B执行器。9B runner在模型初始化前锁定4B run证据SHA、相同seed manifest、60/60完成状态和扩模决定；没有修改已执行的4B runner、plan或outcome。

## 质量结果

| 指标 | Qwen3.5-4B | Qwen3.5-9B |
|---|---:|---:|
| 严格通过 | 49/60（81.67%） | 55/60（91.67%） |
| train | 33/40 | 39/40 |
| validation | 16/20 | 16/20 |
| semantic mismatch | 9 | 4 |
| schema mismatch | 2 | 1 |
| timeout / OOM / truncation / retry | 0 | 0 |

按领域：

| 领域 | 4B通过 | 9B通过 |
|---|---:|---:|
| state_arithmetic | 5/12 | 9/12 |
| constraint_selection | 12/12 | 12/12 |
| policy_resolution | 12/12 | 11/12 |
| context_aggregation | 10/12 | 12/12 |
| clarification | 10/12 | 11/12 |

9B的最终自动决定是`hold_for_protocol_review`：虽然通过数达到55，但语义错误为4，未满足`pass>=54且semantic<=3`的天花板暂停条件；9B之后没有继续运行thinking或其他模型。

## 质量互补性与训练门禁

| 配对结果 | 请求数 |
|---|---:|
| 两者都通过 | 47 |
| 仅4B通过 | 2 |
| 仅9B通过 | 8 |
| 两者都失败 | 3 |
| oracle通过 | 57/60 |

三个共同失败均来自`quantity_price_total`。两候选有10条通过/失败分歧，但oracle只比最佳单候选9B增加2条。原定门槛实际衡量的是质量互补性：进入300请求矩阵或M0路由训练需要同时满足 oracle 至少48/60、比最佳单候选至少多6条、每个候选至少3条独有成功、互补成功跨至少2域。本轮未满足“+6”和“双方各≥3”，因此：

1. 不启动候选条件化路由训练；
2. 不因已有GPU缓存而继续扩大模型；
3. bridge保留为开发筛选证据，不能称为独立测试；
4. 下一阶段应优先引入预冻结的公开可执行任务分层样本，而不是继续根据结果自适应造合成seed；
5. 若业务只要求本开发分布上的最高通过率，9B是当前更高质量单候选；若更重视显存和时延，4B仍构成不同资源点，但这不等于路由模型已有足够训练收益。

该门槛不能替代经济路由门槛。47条两者都通过的请求理论上可能安全降级到4B，但本轮没有预注册“保持9B成功集合的节省比例”，也没有测同时常驻、模型切换、排队和线上单价。因此不得据此追溯宣称 bridge 已通过经济路由门槛；后续公开筛选阶段会把质量互补与质量保持降级分成两条独立轨道。

## 时延与显存

| 指标 | 4B | 9B |
|---|---:|---:|
| 模型加载 | 3.303 s | 6.385 s |
| 整轮wall | 30.134 s | 35.196 s |
| 冷请求完成时延 | 1,199.38 ms | 1,225.74 ms |
| 热请求平均 | 429.47 ms | 463.13 ms |
| 热请求中位数 | 431.38 ms | 434.49 ms |
| 热请求P95 | 471.28 ms | 668.49 ms |
| 峰值allocated | 8.54 GB | 18.04 GB |
| 峰值reserved | 8.57 GB | 18.05 GB |

这是离线、单进程、串行、单GPU、参考PyTorch kernel条件下的完成时延，不含网络、排队、线上模型切换，也没有测TTFT。两次模型整轮wall合计约65.33秒，即约0.0181 GPU小时；实际租机费用还包含同步、测试、加载和空闲，因没有时租数据而保持未知。

## 证据与SHA256

4B：

- runner：`e16f6a7b750a8c2c040565ca43662261218427bef9f3f9eb505fc0e68465872b`
- plan：`6992ef2922250946a17799a7b9c96f99393482f8d12a248c6a08032f5598b8c5`
- run.json：`c447002b5da1b53195e80816d2ea6804f33eb209770d99b7a76ace75003fc4cb`
- outcomes.jsonl：`759a4c4ebcc774c1830d3499b8e282977a3316f049a466b4f716b8ff164cc48b`

9B：

- runner：`908b2ed82f5cb2b0c649287501421a1b0b07b7465f315d7f0a2d32d416375144`
- plan：`e06e5c4e5f2b5f1c9c2858ec9ddea8d97e4bb6afacd37f8cf13f3ffb0e7345f0`
- run.json：`2def15b5363ba1974a8778f20aa54cdc1d7fb1630e6b2edd6859ce1b69e98ea5`
- outcomes.jsonl：`8e8389df194c355807eaa88f63918dc0c05d9e8cde7529089f2109dfab1333c7`

原始证据：

- `reports/evidence/bridge-seed-v1-l0-qwen35-4b-v1/`
- `reports/evidence/bridge-seed-v1-l1-qwen35-9b-v1/`

两份远端证据均先复制到MatPool持久化`/mnt/laya-enterprise-router-evidence/`，再下载本地并核对相同SHA256。
