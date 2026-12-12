# bridge-seed-v1 准备记录

日期：2026-09-29  
状态：准备阶段已完成；4B/9B结果另见`reports/bridge-seed-v1-results-2026-09-29.md`

## 决策背景

`medium-seed-v1` 的 Qwen3.5-4B non-thinking 严格通过仅 11/60，命中预冻结的 `pass<=24` 难度审计门禁。即使把8条格式错误全部假设为通过，也只有19/60，因此不运行medium 9B。

`bridge-seed-v1` 是依赖既有开发结果设计的一次性桥接 screen，目的是在简单seed的57/60与medium/hard的11/60之间寻找可比较区间。它不是独立测试、真实企业数据或生产验证，也不会用于声称泛化效果。

## 数据与预声明梯度

- 60条全新AI合成、自包含、确定性任务；
- 5域×3 family×4变体；
- train40 / validation20；完整family和conversation不跨分区；
- 难度梯度：single-step 20、single-condition 20、two-step 20；
- 每题最多6条字典记录，题面174–384字符；
- 每family有4种答案；60个prompt唯一；
- 与pilot/hard/medium无精确prompt重复；
- 输出固定为`{"answer": integer|string}`，答案、rubric和verifier不进入模型输入。

任务只覆盖单步查找/比较、单条件过滤和最多两步关联/筛选。暂不包含集合优化、长事件链或开放式生成。

## shortcut 与位置偏差修复

首次独立复核在GPU推理前发现两个P2：正确项从未落在第4行；四个two-step family可以忽略关键第一步仍全部答对。冻结前已修复并重新生成全部hash：

- 九个四行查找/选择family及linked label的正确位置均覆盖1/2/3/4；
- cost任务加入不满足eligible但全局最低的decoy；
- policy任务加入不满足eligible但全局最新的decoy；
- linked任务轮换目标label并保留三个干扰label；
- unit任务包含2条field/message冲突和2条field为null的合法回退。

独立shortcut复核结果：忽略eligible的cost捷径0/4；忽略eligible的timestamp捷径0/4；恒取第一label仅1/4；恒用message unit仅2/4。后两项剩余通过对应目标恰在第一行或合法回退，符合设计。

## 独立验证

- 从60条模型可见prompt使用替代算法重算，60/60标准答案一致；
- family/conversation跨分区为0，difficulty梯度20/20/20；
- 无完整标准答案JSON泄漏；
- 独立14类攻击审计全部拒绝，覆盖hash、schema、symlink、extra/missing、duplicate key、NaN、重哈希语义篡改和分区篡改；
- protocol focused 7/7、runner focused 6/6；
- runner CPU mock完整执行60条，验证outcome、门禁、冷热标记和全轮显存峰值；
- 完整仓库unittest 151/151、compile和`git diff --check`通过；
- 未发现未解决P1/P2。

上述验证没有使用GPU、网络或付费API。

## 冻结4B执行

首轮只允许运行Qwen3.5-4B revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`：BF16、non-thinking、max input 4096、max new tokens 128、seed 20260929、temperature 0.7、top_p 0.8、top_k 20、单次重复、零重试、1200秒整轮上限。

门禁保持不变：

1. incomplete：不可评价；
2. pass<=24：审计难度，不扩模；
3. pass>=54且semantic<=3：停止扩模；
4. pass 25–53且至少6个semantic error横跨至少2域：才运行9B；
5. 其他情况：暂停协议复核。

bridge若再次整体过难或过易，不继续根据结果无限自适应造seed；后续转向公开可执行任务的预冻结分层抽样。进入300条矩阵仍需满足原定oracle和候选互补门槛。

## 冻结证据

- protocol：`3c99343fc60a68c1dd02952301b289f0d1fe5c3dbad6db62b8ac7fe052185e91`
- runner：`e16f6a7b750a8c2c040565ca43662261218427bef9f3f9eb505fc0e68465872b`
- manifest：`53f810af7c98064a8dabe9f70499c4d395d02d7ada8a6b4cac63244db545327f`
- run plan：`6992ef2922250946a17799a7b9c96f99393482f8d12a248c6a08032f5598b8c5`

相关文件：

- `data/candidate-router-v1/bridge-seed-v1/`
- `data/candidate-router-v1/run-plans/bridge-seed-v1-l0-qwen35-4b-v1.json`
- `scripts/run_bridge_candidate_seed.py`
- `src/enterprise_router/bridge_seed_protocol.py`

当前manifest保持执行前冻结的`data_ready=true`、`execution_ready=false`、`training_ready=false`、`outcome_count=0`，输入manifest不事后改写。后续真实4B为49/60并授权9B，9B为55/60；oracle为57/60但只比最佳单候选增加2条，未达到路由训练门槛。
