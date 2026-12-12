# public-screen-v2-feasibility 准备记录

日期：2026-09-29  
状态：离线协议与 reference-kernel 性能探针已冻结；`execution_ready=false`，尚未运行GPU

## 起因与版本边界

`public-screen-v1` 的4B执行在首条IFEval、52 input token、30秒硬上限处timeout，attempted 1 / completed 0。v1证据保持封存，不覆盖、不续跑，也不把该基础设施超时计入准确率。

v2保持原120条请求、顺序、family、split、官方checker与数据hash不变，只版本化执行可行性协议。它不会读取v1 outcomes，不运行公开题质量推理，不生成pass/fail标签。目标是先回答：在900秒/候选、1800秒双候选预算内，当前reference环境是否值得启动正式筛选。

## 输出容量审计

不能把IFEval统一缩到256或512 token。所选40条中含250、300和600 words的明确下界。冻结上限为：

| 请求类别 | 数量 | max_new_tokens |
|---|---:|---:|
| IFEval，无下界或下界≤200 words | 36 | 1024 |
| IFEval，201–400 words | 3 | 1536 |
| IFEval，401–600 words | 1 | 3072 |
| GSM8K | 40 | 256 |
| BBH | 40 | 256 |

120条最大输出容量合计65,024 token。构建器为40条IFEval生成仅供容量证明的机械witness，79项官方checker检查全部通过；这些witness不会送入模型，也不证明真实题目回答质量。正式Qwen tokenizer容量仍待GPU环境预检，因此计划保持`execution_ready=false`。

## 合成性能探针

探针使用与公开题无关的合成token IDs，固定BF16、greedy、non-thinking、batch 1、cache true和`min_new_tokens=max_new_tokens`：

| 顺序 | 用途 | 输入token | 输出token | 硬上限 |
|---|---|---:|---:|---:|
| 0 | warmup | 64 | 64 | 30s |
| 1 | measure | 64 | 64 | 30s |
| 2 | measure | 64 | 256 | 60s |
| 3 | measure | 4096 | 64 | 60s |
| 4 | measure | 4096 | 256 | 90s |

父进程全局上限180秒，任何timeout、OOM、NaN、正无穷、长度不符或进程异常立即停止，零重试。只输出`feasibility.json`。逐token `FiniteLogits` CUDA reduction及Python布尔同步计入generation时间，因此得到的是含有限值检查开销的保守有效吞吐，不是纯decode token/s；正式后续runner若获准，必须保持相同检查配置。

## 修正后的预算门槛

最初方案错误地累加120个单请求最小30秒watchdog，导致最少3630秒、可行域为空。冻结前已修正为“预测”和“异常保护”分离：

```text
r_safe = min(四次测量的 output_tokens / synchronized_generation_seconds)
E_i = 1.5 × B_i / r_safe + 1.0
E_model = T_spent + ΣE_i + 30
D_i = max(30, ceil(5 + 2 × B_i / r_safe))
```

`E_model≤900`用于决定是否值得开始；`D_i≤300`是单请求异常保护，不参与求和；实际执行仍受900秒父进程硬上限约束。预测不是完成保证，1.5裕量和1秒周边开销也不是统计置信界。独立复算在`r_safe=200 token/s`、`T_spent=60s`时为697.68秒并可准入，`r_safe=100/10/1`均拒绝。

reference探针失败只说明未通过本次保守费用门槛，不证明自然EOS必然超过900秒。失败后才允许另行冻结optimized环境；不会自动安装latest kernel，也不会在质量执行途中切换环境。优化方案必须锁定Torch/CUDA/Transformers/Triton/kernel wheel或源码commit，并证明实际命中优化分支。

## 冻结证据与验证

- module：`8437f2415ec337289b166ecae16b48096373b906bb39a140920a6de7ebea87f8`
- plan：`8fe3dbf5646cd531c8701366927da26e75be2a95ef9442e6cc5907b13bbb1e6c`
- v1 requests：`32d1223a20c06d3eabd156237ae4a094f93a5073eb66309f53b320e8d966c4c6`
- v1 manifest：`a46b4d9449029eb12ac153b0e2a4b159949160eb4561600b3716135391fc723b`

独立CPU stub确认精确5次生成及参数；10类篡改/路径攻击均被拒绝。focused unittest 11/11、全量191/191、compileall、`git diff --check`通过，当前无未解决P1/P2。

模型身份核验绑定revision以及config、tokenizer、chat template和shard index hash，没有逐块校验全部权重内容，不能称完整权重hash验证。
