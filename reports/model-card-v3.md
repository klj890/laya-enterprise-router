# Laya 企业知识库路由研究模型卡

## 研究用途

本项目对中文会话中的任务选择信息来源。固定选项顺序为 `retrieve`、`skip`、`clarify`。`retrieve` 表示还需额外企业资料，`skip` 表示可直接处理或调用已指定的实时工具，`clarify` 表示用户还需补充对象或任务条件。知识库权限、工具执行、规则有效性和答案生成均由下游另行处理。[数据卡](data-v3-card.md) · [研究结果](thesis-research-summary.md) · [评估协议](evaluation-protocol-v3.json)

## 权重和策略

| 路径或运行名 | 身份和用途 | 策略 |
|---|---|---|
| `checkpoints/final` → `checkpoints/run-3` | 当前本地开发入口。权重 SHA-256 `bcef88d944f676adfe4f53b1d4d570142c36887954466cd3a6bfc94d4bf880d9` | 旧策略关闭自动 `skip`。原始模型的 `skip` 回退为 `retrieve`。API 分别返回 `model_choice` 和 `action`。 |
| `e3-v3-seed73-rebuild` | E3 配方重建的研究候选。权重 SHA-256 `5e1163ae6cd2b40e35d3949c8de5b2a3001c74001b6e2afb4e82dbfd9141af6f` | temperature=1，候选策略标记 `deployment_ready=false`。用原始分类脚本评估，直接加载为服务会被运行时拒绝。 |

多语言基础模型固定到原项目记录的快照，本地候选按监督交叉熵微调。重建 E3 从重建 E1 seed42 继续，使用 seed73、FP32、256 token 分类输入上限、128 token 选项上限，解冻最后一个编码器层。900 个优化步中选中第 9 轮，验证 NLL 为 0.4471。重建训练只使用 train 和 validation。VM 的哈希核验及 CPU 冒烟是已归档的历史证据。恢复后使用重建运行名与对应哈希，历史训练中的同 seed 候选另有记录。[固定基础快照](https://huggingface.co/convaiinnovations/laya/tree/55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851) · [重建证据](validation-implementation-2026-11-29.md#重建与因果对照)

## 评估和限制

重建 E3 的短 validation 为 **211/240**，长 validation 整题为 **19/80**。长整题 2/4/8 项分别为 **11/27、4/27、4/26**。该长验证集的 121 个 `skip` 子任务都要求实时工具，覆盖有限。部分实验结构还存在已验证的编号捷径。诊断、混合和词法对照需与主面板结果分别报告。论文的 80% 为长整题研究目标。正式 E3 校准、独立盲测和真实 RAG 集成的状态详见验证报告。[配对区间和样本限制](validation-implementation-2026-11-29.md#冻结开发结果的逐请求配对复核) · [正式验证待办](validation-implementation-2026-11-29.md#剩余验收)

本机 API 默认使用短请求路径。可显式启用 `--long-task` 做结构实验。该模式覆盖已支持的清单版式，超预算或可能截断时返回 `unsupported`，并输出子任务动作。进程内 API 冒烟核验动作，离线分发回放另用合成后端。真实检索、工具、生成和网络时延需要在各自环境下测量。[长请求工程记录](validation-implementation-2026-11-29.md#长请求工程)

## 追加开发实验（2026-12-12）

冻结 run-3 编码器并在内存拟合的岭回归与默认服务使用不同的分类头。它在原短验证正确 233/240，在自由对话正确 15/64。结构化对照中按对象检查语义和取值，检索仍漏掉 104/512。上述实验未导出新的部署权重。原服务默认策略在同一自由对话上触发 33/41 次非检索误判。[数据局限与复验](dialogue-shortcuts-2026-12-12.md) · [相似字段失败](evidence-sufficiency-2026-12-12.md)

## 本地复现和恢复

在项目根目录使用已有 `.venv`。以下检查核对四份 train/validation 输入、当前 `run-3` 权重与策略、E3 历史归档记录。MPS 冒烟在宿主机执行，首次路由用时与进程启动一起记录。只核对文件时可省略 `--smoke-device mps`。输出路径需是新文件。

```bash
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv/bin/python scripts/audit_research_handoff.py --smoke-device mps \
  --output /tmp/laya-handoff-check.json

PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python scripts/audit_research_comparisons.py \
  --output /tmp/laya-paired-comparisons.json
```

有已取回或已挂载的 E3 目录时，为前一条命令加 `--e3-checkpoint /实际路径/e3-v3-seed73-rebuild`，检查权重字节、必要文件、训练记录和候选策略。只有归档记录时，报告会明确标记核验的是历史记录。若需从本机重新训练，使用 [重建脚本](../scripts/rebuild_e3_candidates.sh)，传入两个新空目录，分别存临时训练工作区和小体积证据。完整重建候选需要可用空间或已授权的外部工作盘。跨主机归档的已有操作见 [迁移脚本](../scripts/archive_rebuilt_checkpoint.sh)，需按实际使用时的授权和空间执行。[本次文件与 API 核验](evidence/research-handoff-2026-11-29.json)

本地启动或从实验长路径回到默认路径时，先停止原实验进程，再显式用 `run-3` 启动。检查 `/health` 就绪后，用一个已知短请求调用 `/route`。此方式可在 `final` 链接和其他 checkpoint 目录之外固定启动路径。

```bash
./run.sh serve --model checkpoints/run-3 --device mps
```
