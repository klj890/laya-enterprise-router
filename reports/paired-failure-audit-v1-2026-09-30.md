# 4B/9B 共同失败：可重放人工复核包

日期：2026-09-30。`reports/evidence/paired-failure-audit-v1/` 是从不可变公开开发集4B/9B原始响应和冻结checker重新生成的 **39条共同失败复核材料**，不是新标签或独立测试。

| 来源 | 共同失败 |
|---|---:|
| BBH | 19 |
| GSM8K | 16 |
| IFEval | 4 |

其中双方均在原输出cap处截断18，双方均完整生成却严格不匹配20，4B截断而9B严格不匹配1；这只是原冻结协议中的执行/评分事实。两模型oracle仍为81/120，低于96/120门槛。截断不等于更高cap下仍会失败；严格不匹配也不自动证明答案本身错误，可能涉及格式/抽取或checker边界。

在20条双方完整严格不匹配中，18条为BBH选项题；两模型在这18题上都输出了参考选项列表内的单个 `(字母)`，但与冻结期望选项不同，且每份响应仅3个输出token。这是可机械核验的“有效选项格式但标签不符”，不是预算耗尽；加大output cap不应被当作这些题的既定解法。余下2条为IFEval多约束题，具体违约条款仍待逐条人工复核。

`review.jsonl` 逐条包含请求全文、原verifier/参考、原cap、两模型完整响应及SHA-256、使用token、finish reason、冻结失败类型、原outcome哈希。`summary.json` 记录上游证据与数据SHA-256及39条统计。每条 `review_status=pending_human`，类别和备注均为 `null`；没有冒充已做语义人工审核。两个文件本地SHA-256分别为 `29420a5769f0aaf44381052b31366c8354c0c9ac73a12dcdf85a0e20180787fa` 和 `a665c85e13bab07e897bdbf7dc69de37833c39eb867aef9cafb9cda7a5c081b2`。

复核时应按题逐一判断：参考/请求是否可回答、模型是否给出有效答案但格式不合约定、是否真的答错、是否仅因cap耗尽无法评分、verifier是否存在边界问题，并记录不确定性与审核人。任何建议改prompt/cap/checker都另建版本，不能修改本包或旧4B/9B分数。只有完成独立人工复核并冻结下一版本后，才讨论新GPU诊断；本包本身不放行正式训练。

生成命令：

```bash
PYTHONPATH=src .venv/bin/python scripts/audit_paired_screen_failures.py \
  --dataset data/candidate-router-v1/public-screen-v1 \
  --four-evidence reports/evidence/public-screen-v4b-batch8-4b-quality-v1 \
  --nine-evidence reports/evidence/paired-screen-next-v1/run \
  --v5b-evidence reports/evidence/public-screen-v5b-batch8-9b-feasibility-v1 \
  --output reports/evidence/paired-failure-audit-v1
```

输出目录必须不存在；`load_bundle` 会重新加载上游证据、重算checker与内容并拒绝漂移。当前这是机器整理完成、**人工审核待办**，不是客户验证结论。

独立测试额外逐行核对原题、参考、两边cap与响应，并做了篡改/缺失/拒绝覆盖检查；定向9/9、全仓240/240通过。目标Python文件 `ruff check` 通过，`git diff --check` 通过。人工语义复核仍为0/39。
