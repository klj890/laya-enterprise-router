# 第 30 轮　能否根据已有信息决定继续或澄清

2026-12-12，拟合前固定。沿用 R29 清单 `02d2b74a4a719a3973b69780a4fd3f020ac207e8a310d0a96dfb313c9fb8034a`。这是已看过失败模式的开发研究。所有材料均为 AI 合成，不用测试、挑战或校准分区，不改变输入来帮助过关。

## 实验设计

冻结本地 run-3 编码器和 R29 W、T、J、Joint。新增一个可独立否决的二分类器。在固定编码、类别权重和零阈值下，分别用岭回归及逻辑回归拟合四组旧训练集。

* A 为 v2 全部 300 条。B 为 v3 按四个领域各抽 25 个完整三元组，排序后随机数种子 3001，合计 300 条。比较等行数、等领域标签配比下来源变化，家庭数、历史比例、写法也会变。
* C 为 v3 全量 1200 条，包含 B。D 为 A 加旧上下文 108 条。C−B 检查同源扩量，D−A 同时改变历史类型与规模。无新训练样本。保存抽样 ID、类别及历史分布。主比较预定 D 逻辑回归对 W，D 岭为同源对照。其余全报，不选最高分。
* 以现有动作是否无需澄清作为可继续的代理标签。其混入材料缺失、任务歧义等原因。没有独立的原意标注，不能区分直接看懂和靠纠错看懂。沿用旧任务与历史提取，历史非空时使用联合输入，否则只看任务。统一把文本分段为 user 消息。只在预测应澄清时覆盖 W 路由，允许原路线继续保留自己的澄清。
* 报 R29 原封 12 族 × 9 条的二分类、三路正确、误澄清、漏澄清、缺参和恢复同对正确、全族、按版本正确。比较 6 份原开发面板，独立长请求按 24 族有放回抽样 10000 次，种子 2701，沿用原请求全对差值区间。另看 C_dev、N_dev 对象确定性。若仅靠多问换来召回、恢复对未改善或旧面板退化，不能建议替换。即使改善也需未见族验证。
* Apple Silicon 宿主 MPS FP32，CPU FP64 拟合。W、D 岭、D 逻辑分别独立进程正逆序各一次。沿用 R29 eager 同批编码任务和联合输入，按批 16 上限，含序列化到同步，加载与首请求单列，另预热四次。72 个请求乱序种子 2801、2802，第一遍另计 336 单项种子 2803。报告 P50/P95、吞吐、内存和预测一致性，不把两遍小差异当作性能改善。

## 公式

令 $x$ 为冻结的归一化向量，$a$ 为旧动作，$n_y$ 为类别计数。两类权重和各一半。$s=x^\top w+b$，截距不惩罚，$\lambda=10^{-3}$。

$$
y_i=2\,\mathbf{1}[a_i\ne\mathrm{clarify}]-1,\qquad \omega_i=(2n_{y_i})^{-1},\quad
L_R=\sum_i\omega_i(s_i-y_i)^2+\lambda\lVert w\rVert_2^2 . \tag{F94}
$$

逻辑目标与 Newton 步。$Z=[X,\mathbf 1]$，$\theta=(w,b)$，$P$ 为末位零、其余一的对角阵，$p_i=\sigma(s_i)$，$t_i=(y_i+1)/2$。从零开始，梯度最大绝对值小于 $10^{-9}$ 时停止，最多 30 步。

$$
\begin{aligned}
L_L&=\sum_i\omega_i\log(1+\exp(-y_i s_i))+\tfrac{\lambda}{2}\lVert w\rVert_2^2,\\
g&=Z^\top(\omega\odot(p-t))+\lambda P\theta,\quad
H=Z^\top\operatorname{diag}(\omega\odot p\odot(1-p))Z+\lambda P,\\
\theta'&=\theta-H^{-1}g .
\end{aligned}\tag{F95}
$$

记 $s_q,s_{hq}$ 为同一头的两个读数，$h$ 为空时 $s_*=s_q$，否则 $s_*=s_{hq}$。历史恢复须同时满足末句不足和完整输入足够。此读数只描述模型行为。

$$
\hat a=\begin{cases}\mathrm{clarify}&s_*<0\\a_W& s_*\ge0\end{cases},\qquad
\hat r_{\rm hist}=\mathbf1[h\ne\varnothing,\ s_q<0,\ s_{hq}\ge0].\tag{F96}
$$

对同族缺参 $m$、补历史 $h$，同时考查二分类跨界与最终动作成对成功。用四个保义变体相对原句的 Bernoulli KL 描述逻辑头漂移（自然对数，概率截到 $[10^{-12},1-10^{-12}]$，未做概率校准）。仅用于测量，不对开发集反传。

$$
\begin{aligned}
R_{\rm pair}&=\tfrac1{12}\sum_f\mathbf1[s_{fm}<0\le s_{fh}],\quad
A_{\rm pair}=\tfrac1{12}\sum_f\mathbf1[\hat a_{fm}=a_{fm},\hat a_{fh}=a_{fh}],\\
D&=\tfrac1{48}\sum_{f,v}\left[p_{f0}\log\tfrac{p_{f0}}{p_{fv}}+
(1-p_{f0})\log\tfrac{1-p_{f0}}{1-p_{fv}}\right].
\end{aligned}\tag{F97}
$$
