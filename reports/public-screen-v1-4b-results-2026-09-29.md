# public-screen-v1 4B 执行结果

日期：2026-09-29  
状态：首请求触发硬 timeout，按冻结协议停止；9B 未授权

## 执行范围

- 服务器：MatPool，单张 NVIDIA A100-PCIE-40GB；
- 模型：Qwen/Qwen3.5-4B，revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`；
- runtime：Python 3.12.4、PyTorch 2.6.0+cu124、CUDA 12.4、Transformers 5.17.0；
- 精度与解码：BF16、greedy、non-thinking；
- 冻结预算：IFEval 1024 output tokens，30秒/请求、900秒/模型、1800秒总计、零重试；
- 付费 LLM API：0。

运行前，远端数据 manifest、protocol、runner、4B plan 与本地冻结 hash 全部一致；22项相关测试通过，其中3项因上游源码 checkout 不在远端而跳过。数据 audit 为120条，CUDA与A100可见。

## 停止结果

| 指标 | 结果 |
|---|---:|
| 计划请求 | 120 |
| attempted | 1 |
| completed | 0 |
| timeout | 1 |
| 未执行 | 119 |
| wall | 39.501秒 |
| 模型加载 | 3.405秒 |
| tokenizer预检 | 0.807秒 |
| 峰值allocated / reserved | 8.41 / 8.42 GB |
| 9B扩模授权 | false |

首条是 IFEval，输入52 token；生成在30秒父进程硬 deadline 前没有完成，因此记录 `status=timeout`、`output_tokens=0`。该记录是基础设施/协议可行性结果，不是质量错误，也不能把0/1写成模型准确率。后119条未执行，不能按失败计数。

Transformers 明确报告 `causal_conv1d` 与 `flash-linear-attention` 优化 kernel 未安装，回退到正确但更慢的 reference PyTorch 实现。这与超时相符，但单个超时不足以证明唯一根因。冻结协议要求零重试并在非严格答案错误时停止，因此没有放宽 deadline、缩短输出或继续运行9B。

进程退出后 GPU 占用为0 MiB、空闲40464 MiB。远端证据同时复制到 `/mnt/laya-enterprise-router-evidence/public-screen-v1-4b-qwen35-v1/` 并下载本地。

## 证据 SHA256

- run.json：`35f917a00571bac68a50d7eb0503deaa92b65da2adf78c097b4f0829a44dfe31`
- outcomes.jsonl：`a9442bccb86e88088e30b4be4887524bf009111724505008ff27351237698d61`
- plan.json：`8cf26502ea463226245d2f1fe3d8acdf968befbfea6456ff6b07b4d9e4a05b5d`

本地目录：`reports/evidence/public-screen-v1-4b-qwen35-v1/`。

## 后续决策

`public-screen-v1` 保留为失败的冻结协议证据，不覆盖、不续跑。下一步应在服务器关闭后离线设计版本化的 `public-screen-v2` 可行性探针，优先比较安装匹配版本的优化 kernel 与重新冻结 IFEval 输出/deadline；先做少量、不计质量的执行 smoke，再决定是否重新运行120条。任何 v2 结果都不能与 v1 未完成记录混合。
