# Laya 企业知识库路由微调

本项目在 Apple Silicon 本机训练 Laya multilingual 的决策头，输出 `retrieve`（查知识库）、`skip`（直接处理或调用实时工具）、`clarify`（先澄清）。它判断信息来源，不生成业务答案，不负责知识库权限或选择生成模型。

## 研究结论与复现

[2026-12-12 研究总报告](reports/research-report-2026-12-12.md) · [实验日志](reports/experiment-log.md) · [训练数据诊断](reports/dialogue-shortcuts-2026-12-12.md) · [材料充分性](reports/evidence-sufficiency-2026-12-12.md)

v3 在合成开发集上完成训练与对照。冻结编码器的混合读出在旧短验证正确 233/240，在保留相同末轮、改变历史的自由对话上只正确 15/64。仅凭末轮标点就能在短训练的家族四折中猜对 1,200/1,200。长请求也未达到开发目标。默认保留 run-3，关闭自动 skip，长路径仅显式启用。没有通过独立盲测或企业验收。训练前可用项目虚拟环境运行只读审计，输出需为新路径。

```bash
out=$(mktemp -d)
PYTHONPATH=src .venv/bin/python scripts/audit_train_signals.py --output "$out/train-signals.json"
```

## 默认模型的 v2 数据与标注

run-3 的第二阶段数据在 `data-v2/*.jsonl`：**516 条独立编写的合成场景**，覆盖技术、运维、运营、常规/行政。训练300、验证72、校准72、新测试72；每个领域的retrieve/skip/clarify均衡，所有类别含单轮与多轮。场景及标签由AI协助编写、规则映射及代理审核，没有真实客户记录或实际企业事实答案，尚未经企业领域专家验收。

每条记录包含领域、标签、标注理由、完整对话、场景组、来源和分区。例子：企业 SDK 兼容范围 → retrieve；读取当前 Pod 状态 → skip；读日志并结合内部事故复盘 → retrieve；仅翻译给定内部文档 → skip；无历史的“它能用吗” → clarify。

标签指完成请求是否需要额外企业资料，不表示对应知识库已有答案。实时查询本身不算 RAG。已有对话能恢复对象时应继续任务；仅缺少答案时不能标成 clarify。

少量客户指代场景仍需补足客户/session语境，已标记在 `data-v2/annotation-review.json`。本轮训练及测试数据保持不可变；这些标注歧义不能作为确定业务验收。

第一阶段的数据保留在 `data/`：1,344条模板记录、80个家族，另有52条边界诊断。模板测试75%而边界诊断38.46%，因此补充自然场景并在新的固定测试集上验证；旧测试不会转入训练。最终指标仍只是小型中文合成实验，不能作为企业生产准确率，也未验证英文等其他语言。详见 `reports/results.md` 和 `reports/dataset-v2-audit.md`。

## 本机安装与使用

Python 3.13，依赖版本见 `requirements.lock.txt`。需要支持 PyTorch MPS 的 Apple Silicon；CPU 可运行但未承诺速度。

```bash
cd /Users/wangtao/claude_project/laya-enterprise-router
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.lock.txt
export PYTHONPATH="$PWD/src"
./run.sh infer --model checkpoints/final --text '公司 SDK 支持哪些 Python 版本？'
./run.sh evaluate --help
```

当前本地开发入口是 `checkpoints/final`，指向 `checkpoints/run-3`。权重不纳入 Git，历史候选在磁盘清理后可能只保留哈希、训练记录和归档证据。CLI 支持 `--state-json` 传入完整对话。调用时保持 schema、选项顺序、长度和 FP32 配置一致。E3 归档核验、离线复现及固定 `run-3` 启动方式见 [研究模型卡](reports/model-card-v3.md)。

## 训练与复现

基础权重存放于 `checkpoints/base`，来源 `convaiinnovations/laya` multilingual，固定快照 `55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851`。编码器和 act_head 冻结，只训练 type_emb/head/scorer 共 14,770,945 个参数，监督交叉熵；本实现没有运行官方 RLCD 或全量微调。

```bash
./run.sh dataset --output data
./run.sh challenge
./run.sh dataset_v2 --output data-v2
./run.sh train \
  --base-model checkpoints/base --data-dir data --output checkpoints/replay-v1 \
  --device mps --epochs 12 --patience 3 --batch-size 4 --accumulation 4 \
  --max-len 256 --head-max-len 128 --lr 0.0003 --seed 42
./run.sh train \
  --base-model checkpoints/replay-v1 --data-dir data-v2 --output checkpoints/replay-v2 \
  --device mps --epochs 12 --patience 3 --batch-size 4 --accumulation 4 \
  --max-len 256 --head-max-len 128 --lr 0.0001 --seed 42 --balanced-loss
./run.sh evaluate --base-model checkpoints/base --trained-model checkpoints/final \
  --data-dir data-v2 --device mps --output reports/evaluation-replay.json
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

合成开发阶段可用隔离回归入口。它排除直接读取封存分区的测试，并在 Python 进程内拦截对这些数据文件的意外打开。

```bash
PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv/bin/python scripts/verify_research_development.py --output /tmp/laya-development-regression.json
```

输出目录必须为空。验证集 NLL 选择最佳轮次；独立校准集拟合温度，并选择保守 skip 阈值（经验精度≥99%，至少覆盖20条）。测试集和挑战集仅用于最终评估。低置信度 skip 回退到 retrieve；校准集达到 99% 经验精度不等于生产保证，实际 skip 覆盖率及误跳过必须另行验证。本轮最终模型的自动 skip 默认关闭，`model_choice` 保留原始分类，`action` 是策略后的结果。

## 常驻开发 API

```bash
./run.sh serve --model checkpoints/final --device mps
curl http://127.0.0.1:18082/health
curl http://127.0.0.1:18082/route -H 'Content-Type: application/json' \
  -d '{"state":[{"role":"user","content":"按公司运维手册说明生产回滚步骤"}]}'
```

模型只在服务启动时加载一次，推理串行执行，默认仅绑定本机。请求不支持覆盖 schema；多轮请提交按时间排序的完整 state。命令行 `infer` 每次启动会重新加载权重，其总耗时不能当常驻决策延迟。`--long-task` 为显式启用的实验路径。恢复默认路径时停止实验进程，使用 `./run.sh serve --model checkpoints/run-3 --device mps` 启动并重新查询 `/health`。研究结论及正式校准和盲测状态见 [研究总结](reports/thesis-research-summary.md)。

## 成本与后续数据

本轮不调用收费 API，模型加载与训练均本地。费用不包含设备折旧和电力，不能据此宣称零总成本。冻结编码器降低训练内存；推理仍运行整个编码器，微调不会自动缩小模型或明显加速。

接入企业前，建议收集去标识的真实问题，覆盖各业务线、隐含企业语境、多轮省略、实时工具与知识库混合请求。按用户会话及时间隔离，人工复核标注，用独立测试集检查企业知识问题的漏检率，再决定是否启用自动 skip。合成数据不能替代这一轮验收。

基础模型来源：[Laya 源仓库](https://github.com/NandhaKishorM/laya)、[模型卡](https://huggingface.co/convaiinnovations/laya)。基础权重及上游代码的使用和分发需遵循各自许可。
