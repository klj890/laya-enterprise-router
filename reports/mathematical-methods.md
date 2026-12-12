# 企业 RAG 三路路由研究　数学方法与实验对照

更新于 2026-12-12。供论文的方法、实验设计和误差分析章节使用。公式按实际程序回溯，统一了符号。等价变形及解释用例不代表额外的实验。主线是三路路由，附录的候选生成模型筛选属于另一项研究，不可混用其指标或样本。

[实验日志](experiment-log.md) · [早期训练](results.md) · [研究总报告](research-report-2026-12-12.md) · [公式数值核对](evidence/formula-checks-2026-12-12.json)

## 1　论文查找表

| 研究阶段 | 使用的公式 | 可以核对的材料 |
|---|---|---|
| 原生 Laya 微调与校准 | F01–F06，分类概率、损失、温度、策略 | [历史训练与分组验证](validation-implementation-2026-11-29.md) |
| 第一轮，对象和材料归属 | F07–F10，池化、文本重合、关系特征、岭回归 | [第一轮](short-evidence-binding-2026-12-12.md) |
| 第二轮，字段与取值 | F07、F11，余弦、约束下的阈值、充分性 | [第二轮](evidence-sufficiency-2026-12-12.md) |
| 第三轮，表面线索与对话诊断 | F12–F13，按家族留出查表、字符朴素贝叶斯 | [第三轮](dialogue-shortcuts-2026-12-12.md) |
| 第四、五轮，训练迁移和删除输入 | F07、F09–F10、F14，冻结读出、差分监督 | [第四至六轮](context-transfer-2026-12-12.md) |
| 第六、七轮，交叉与备注干预 | F14–F16，成对、四项差分、不变性 | [第七轮](note-control-2026-12-12.md) |
| 第八、九轮，训练来源与未见模板 | F09–F10、F14、F17，等权拟合、类别原型 | [第八至十轮](long-transfer-2026-12-12.md) |
| 第十轮，正文、澄清并集和背景替换 | F13、F18、F20 | [原始输出](evidence/context-dispatch-2026-12-12/results.json) |
| 第十一轮，相关性判断 | F07、F18–F20，两个训练分界及逻辑交集 | [第十一轮](evidence/evidence-gate-2026-12-12/results.json) |
| 第十二轮，独立澄清判断 | F18、F21，类别等权及有条件改判 | [第十二轮](evidence/missing-arguments-2026-12-12/results.json) |
| 评价与误差分析 | F22–F29，按类、整题、配对、区间、预算、上界 | [开发协议](../src/enterprise_router/protocol.py) |
| 第十二轮追加分析 | F33，固定三字段后比较另一字段 | [缺参敏感性](evidence-and-missing-2026-12-12.md) |
| 候选模型选择扩展 | F30–F32，受约束选择、分数校准和独立认证 | [独立分支的研究记录](validation-implementation-2026-11-29.md) |

### 符号和单位

- $r$ 是完整请求，$I_r$ 是其参考子任务集合，$m_r=|I_r|$。短请求也算一个请求，$m_r=1$。$N$ 为当前数据中子项数，$R$ 为完整请求数，$g$ 表示场景家族。同一家族内的不同措辞或不同背景不视为独立样本。
- $i$ 为子项或短请求，$q_i$ 为当前任务文字，$h_i$ 为历史与共享材料。$y_i$ 为参考动作，$\hat y_i$ 为模型动作，$a_i$ 为策略后的动作。三类索引固定为 $K=$ retrieve、$S=$ skip、$C=$ clarify。$S$ 分直接处理和实时工具，按执行类型另报。
- $e_{y_i}$ 是三维独热列向量，$\mathbf 1[\cdot]$ 表示条件成立取 1，否则为 0。$\|\cdot\|_2$ 为欧氏范数，$\|\cdot\|_F$ 为矩阵元素平方和开方。对数取自然对数。空分母记为无支持，不以零分替代。
- 以下训练公式的求和范围仅为拟合分区。只在评价时用开发标签计算得失。温度和策略部分说明历史流程，第四至十二轮未执行正式概率校准。每轮验证所用脚本以对应报告和哈希为准。

## 2　神经分类器和历史校准

**F01　原生三类概率。** 对网络输出的三个分数 $z_{ik}$，温度 $T>0$。训练取 $T=1$，不含阈值的原始动作取最大分。温度不会改变最大类的排序。

$$
p_{ik}(T)=\frac{\exp(z_{ik}/T)}{\sum_{j\in\{K,S,C\}}\exp(z_{ij}/T)},\qquad
\hat y_i=\arg\max_k p_{ik}(T).
\tag{F01}
$$

**F02　监督交叉熵。** 单项损失 $\ell_i=-\log p_{i,y_i}(1)$。普通样本等权与完整请求等权分别为

$$
L_{\rm row}=\frac1N\sum_i c_{y_i}\ell_i,\qquad
L_{\rm req}=\frac1R\sum_r\frac1{m_r}\sum_{i\in I_r}c_{y_i}\ell_i.
\tag{F02}
$$

默认 $c_k=1$。只有启用训练类别平衡参数时才用 $c_k=N/(3N_k)$，$N_k$ 为训练标签计数。程序以累积窗口的样本数或请求数归一化，按梯度范数裁剪，再由 AdamW 更新可训练参数。历史 run-3 的学习率为 $10^{-4}$、批量 4、累计 4 批、种子 42、实际 228 次更新。E 系列的各自参数应以相应训练记录为准。[训练实现](../src/enterprise_router/train.py)中的 `balanced_class_weights`、`request_weighted_nll` 和训练循环是三个独立检查点。

**F03　双头因子化。** 设 $u_i=\sigma(z_i^{\rm clear})$ 为任务明确概率，$v_i=\sigma(z_i^{\rm knowledge})$ 为任务明确条件下需要企业资料的概率，$\sigma(z)=1/(1+\exp(-z))$。由条件概率乘法得到

$$
(p_{iK},p_{iS},p_{iC})=(u_iv_i,\ u_i(1-v_i),\ 1-u_i).
\tag{F03}
$$

三者和为 1。代码使用对数 sigmoid 后相加以保证数值稳定。仅对 E2/E3 类双头模型使用这一分解。

**F04　双头训练和验证的区别。** 令 $b_i=\mathbf1[y_i\ne C]$，$k_i=\mathbf1[y_i=K]$，$J_r=\{i\in I_r:b_i=1\}$。二元交叉熵为 $B(t,p)=-t\log p-(1-t)\log(1-p)$。训练时先分别在请求内求平均，再将两项相加。

$$
\begin{aligned}
L_{\rm train}&=\frac1R\sum_r\left[
\frac{\sum_{i\in I_r}B(b_i,u_i)}{m_r}
+\frac{\sum_{i\in J_r}B(k_i,v_i)}{\max(1,|J_r|)}\right],\\
L_{\rm val}&=-\frac1R\sum_r\frac1{m_r}\sum_{i\in I_r}\log p_{i,y_i}.
\end{aligned}
\tag{F04}
$$

若请求全部需要澄清，知识头训练项为零。验证时知识头有效项随联合负对数似然除以 $m_r$，训练时除以明确子项数。比如两项请求只有一项明确，知识损失在训练中权重为 1，在验证中为 1/2。[实现](../src/enterprise_router/factorized.py)见 `request_factorized_losses` 和 `request_joint_nll`。

**F05　历史温度选择。** 仅在指定温度拟合集 $\mathcal D_T$ 上最小化逐条平均负对数似然。

$$
T^*=\arg\min_{T\in\{0.50,0.51,\ldots,5.00\}}
-\frac1{|\mathcal D_T|}\sum_{i\in\mathcal D_T}\log p_{i,y_i}(T).
\tag{F05}
$$

[历史 run-3](results.md) 得到 $T=2.53$。451 个候选点，平局取先出现的点。该数不能套用在后续岭回归分数上。

**F06　原始分类与策略动作。** 历史 skip 策略按 skip 概率四位小数构建候选，$A_t$ 是原始预测为 $S$ 且分数不低于 $t$ 的集合。在至少 20 例且经验精确率至少 0.99 的可行集合中最大化覆盖数。

$$
t^*=\arg\max_t |A_t|,\quad
|A_t|\ge20,\qquad
\frac{\sum_{i\in A_t}\mathbf1[y_i=S]}{|A_t|}\ge0.99.
\tag{F06a}
$$

无可行解时禁用自动 skip，原始 skip 回退到 retrieve。当前默认仍是该禁用状态。另有独立的 v3 候选策略

$$
a_i=\begin{cases}\hat y_i,&p_{i,\hat y_i}\ge t_{\hat y_i},\\
\mathrm{abstain},&\text{otherwise}.\end{cases}
\tag{F06b}
$$

其每类阈值网格为 0 至 1 每隔 0.05 取一点，另含 1.000001。按全部门槛是否通过、通过数、正确数、覆盖数及更低阈值的字典序择优。拒答计入未完成。详见 [runtime](../src/enterprise_router/runtime.py) 和 [policy_v3](../src/enterprise_router/policy_v3.py)。两种策略不可拼成一个历史结果。

## 3　输入表示和线性读出

**F07　掩码均值、归一化和余弦。** 隐藏向量 $H_{it}$，注意力掩码 $m_{it}\in\{0,1\}$。令 $E(s)$ 表示下式产生的单位向量。有效特殊标记随掩码纳入。

$$
\bar h_i=\frac{\sum_t m_{it}H_{it}}{\sum_t m_{it}},\qquad
x_i=\frac{\bar h_i}{\max(\|\bar h_i\|_2,\epsilon)},\qquad
s(q,h)=E(q)^\top E(h).
\tag{F07}
$$

非零单位向量的点积即余弦。双段联合编码 $E(q,h)$ 是两段共同输入模型后池化，不能写成 $E(q)+E(h)$。参见 [Laya 冻结读出](../scripts/validate_frozen_encoder.py)和 [Text2Vec](../scripts/validate_cached_semantic_encoder.py) 的 `encoded`。后者为本地固定权重，表示比较思路可对照 [Sentence-BERT](https://aclanthology.org/D19-1410/)。

**F08　对象绑定的文本重合。** 第一轮移除引号内名称并清理后取相邻双字符集合 $G(s)$。对带实体名的候选句 $s_j$，保留重合数最大的所有句子。

$$
b_j=|G(q)\cap G(s_j)|,\qquad J^*=\{j:b_j=\max_\ell b_\ell\}.
\tag{F08}
$$

取目标名是否出现在保留句中，编码为命中、未命中、目标未指定三列，追加在 $x_i$ 后。不适用此语法时为三个零。该式只计交集，不除以并集。详见 [relation](../scripts/short_evidence_panel.py) 与 [add_features](../scripts/validate_short_evidence_binding.py)。

**F09　完整请求等权的多输出岭回归。** 设 $X$ 每行为 $x_i^\top$，$Y$ 每行为 $e_{y_i}^\top$，$W\in\mathbb R^{d\times3}$，$b\in\mathbb R^3$。$w_i=1/(R m_{r(i)})$，总权重为 1，截距不正则化。

$$
\min_{W,b}\ \sum_i w_i\|W^\top x_i+b-e_{y_i}\|_2^2+\lambda\|W\|_F^2,\qquad\lambda=0.001.
\tag{F09}
$$

**F10　闭式解及预测。** 令 $D=\operatorname{diag}(w)$，$\mu_x=X^\top w,\mu_y=Y^\top w$，$X_c=X-\mathbf1\mu_x^\top$，$Y_c=Y-\mathbf1\mu_y^\top$。实现解线性方程组，没有显式求逆。

$$
\begin{aligned}
(X_c^\top D X_c+\lambda I)W&=X_c^\top D Y_c,\\
f(x)&=W^\top(x-\mu_x)+\mu_y,\qquad
\hat y=\arg\max_k f_k(x).
\end{aligned}
\tag{F10}
$$

分数可能小于 0 或大于 1，未作概率校准。平局按固定类序取首类。第八轮原模型在 370 个长子项正确 143 个，整题 11/80。代码见 [fit_readout](../scripts/validate_frozen_encoder.py)。

**F11　第二轮的材料充分性。** 给定训练正、负对的余弦分数，$TP(t)$ 和 $FP(t)$ 分别是分数不低于阈值的正、负对数。训练约束是负对误接受比例至多 5%，在可行网格上按命中数、较高阈值的顺序取最大值。

$$
t^*=\underset{t\in\{0,0.01,\ldots,1\},\,20FP(t)\le n_-}{\operatorname{argmax}_{\rm lex}}
\big(TP(t),t\big).
\tag{F11a}
$$

[原始记录](evidence/evidence-sufficiency-2026-12-12.json)包含 64 对训练分数，$t^*=0.49$，接受正例 60/64、负例 2/64。对已能解析的材料，令 $o$ 为目标，$D$ 为材料字典，$f_o$ 为字段，$v_o$ 为其值，$M$ 为缺值集合。语义完整性组按顺序判定

$$
a=\begin{cases}
 C,&o\text{ 未指定},\\
 K,&o\notin D\ \text{或}\ v_o\in M,\\
 S,&s(q,f_o)\ge t^*,\\
 K,&\text{其余情况}.
\end{cases}
\tag{F11b}
$$

严格字面组以字段是否为问题子串替换相似度条件。公式依赖显式结构，不能直接外推到自然对话。见 [select_threshold 与 decision](../scripts/sufficiency_panel.py)。

**F12　家族折外的表面线索查表。** $s_i$ 为末轮标点序列等可见特征，$F(i)$ 为家族所在折。只统计其他折的计数，未见特征退回其他折的类别先验。

$$
n_{ik}=\sum_{j:F(j)\ne F(i)}\mathbf1[s_j=s_i]\mathbf1[y_j=k],
\qquad \hat y_i=\arg\max_k n_{ik}.
\tag{F12}
$$

当 $\sum_k n_{ik}=0$ 时才使用先验。第三轮末轮标点查表得到 1,200/1,200，说明训练分布允许捷径，不能单凭此证明某个神经模型只用标点。[held_out_counts](../scripts/audit_train_signals.py)。

**F13　字符二、三元朴素贝叶斯。** $V$ 是训练词表，$N_{kg}$ 是字符片段 $g$ 在类别 $k$ 的累计次数，$c_g(q)$ 是观测次数，$N_k$ 是类别样本数。使用加一平滑，忽略未见片段。

$$
L_k(q)=\log\frac{N_k}{N}+
\sum_{g\in V} c_g(q)\log\frac{N_{kg}+1}{\sum_{g'\in V}N_{kg'}+|V|},
\qquad\hat y=\arg\max_k L_k(q).
\tag{F13}
$$

二值对照在训练和推断均以是否出现替代出现次数。第十轮使用计数模式及正文单轮状态。见 [terms 和 fit_naive_bayes](../scripts/validate_text_baselines.py)。

## 4　怎样监督“应该改变”和“不应改变”

**F14　成对差分。** 对训练对集合 $\mathcal P$，令 $\Delta x_{ij}=x_j-x_i$，$\Delta y_{ij}=e_{y_j}-e_{y_i}$。在 F09 上额外增加

$$
L_{\rm pair}=\frac{\alpha}{|\mathcal P|}
\sum_{(i,j)\in\mathcal P}\|W^\top\Delta x_{ij}-\Delta y_{ij}\|_2^2,\qquad\alpha=0.05.
\tag{F14}
$$

共同截距相消。第四轮完整拟合含 $18\binom22+24\binom32=90$ 对。折外单独按当折实际对数归一化。第七轮的附加交叉损失没有取代原有 90 对。第九轮正文原型和岭回归对照没有附加该项。[构造训练对](../scripts/validate_context_transfer.py)。

**F15　四项交叉差分。** 对两种问题和两段背景形成的四个已有单元，分别对输入和独热标签应用同一个算子。只对四格完整且沿两个方向换输入都改变动作的组合 $\mathcal G$ 计分。

$$
\begin{aligned}
D(z)&=\frac{z_{11}-z_{12}-z_{21}+z_{22}}2,\\
L_{\rm cross}&=\frac{\beta}{|\mathcal G|}\sum_{g\in\mathcal G}
\|W^\top D(x_g)-D(e_{y_g})\|_2^2,\qquad\beta=0.05.
\end{aligned}
\tag{F15}
$$

若 $x_{ab}=u_a+v_b$，则 $D(x)=0$。这说明纯加性表征无法从该附加项获得区分信号。系数除以 2 对应程序的尺度，不能漏掉。第六轮 256 条既有样本各参与两次，得到 128 个重叠组合，只有 32 个原家族。第七轮按两侧无备注、均有备注、单侧备注分为 32、32、64 个组合。[squares、interaction 与 fit_joint](../scripts/validate_joint_supervision.py)。

**F16　备注不变与统一求解。** 同一问题、同一归属下加入无关备注，参考标签不变，因此 $\Delta y=0$。第七轮不变组保留 F14，以该项代替 F15。

$$
L_{\rm stable}=\frac{\gamma}{|\mathcal S|}\sum_{(i,j)\in\mathcal S}
\|W^\top(x_j-x_i)\|_2^2,\qquad \gamma=0.05.
\tag{F16a}
$$

把实际启用的各组输入差分和标签差分分别按行堆为 $A_j,B_j$，组内样本数为 $n_j$，附加项总权重为 $\eta_j$，则 F10 的方程变成

$$
\left(X_c^\top D X_c+\lambda I+\sum_j\frac{\eta_j}{n_j}A_j^\top A_j\right)W
=X_c^\top D Y_c+\sum_j\frac{\eta_j}{n_j}A_j^\top B_j.
\tag{F16b}
$$

空组不加入求和。此处 $D$ 为权重矩阵，F15 的 $D(\cdot)$ 为作用于四格的算子。未在所有实验同时启用三种附加损失。见 [第七轮组合](../scripts/validate_note_control.py)、[实际读出](../scripts/validate_frozen_encoder.py)。

## 5　模板迁移、相关性和缺参

**F17　模板等权与余弦分类。** 模板 $t$ 的成员集合为 $I_t$，执行类别 $j$ 的模板集合为 $T_j$。先求模板均值，再按执行类型在模板间等权平均。

$$
c_t=\frac1{|I_t|}\sum_{i\in I_t}x_i,\qquad
d_j=\frac1{|T_j|}\sum_{t\in T_j}c_t,\qquad
\hat y=\arg\max_{k}\max_{u:\,a(u)=k}\frac{x^\top u}{\|x\|_2\|u\|_2}.
\tag{F17}
$$

最近模板组的 $u=c_t$，执行中心组的 $u=d_j$。$a(u)$ 把直接处理和工具映射到 $S$。模板岭回归只将每个 $c_t$ 作为一个等权输入送入 F09。当前实现没有对各 $c_t$ 先归一化再求执行均值。参考 [Snell 等](https://arxiv.org/abs/1703.05175)，本项目未学习新的度量空间。[group_centers、cosine_head 与 heads](../scripts/validate_template_transfer.py)。

**F18　类别等权的二分类岭回归。** 相关性判断将相关记为 $+1$，缺参判断将应澄清记为 $+1$，其余记为 $-1$。训练正负数分别为 $n_+,n_-$，权重为 $w_i=1/(2n_{t_i})$，使两类各占一半总权重，故 $\sum_i w_it_i=0$。用 F10 的权重中心化方式得到

$$
v=(X_c^\top D X_c+\lambda I)^{-1}X_c^\top D t,\qquad
g(x)=v^\top(x-\mu_x),\qquad \widehat b=\mathbf1[g(x)\ge0].
\tag{F18}
$$

代码用线性方程求解。阈值固定为 0，不能理解为 0% 的概率阈值。[fit_relevance_scores](../scripts/validate_task_evidence_mask.py)。第十轮用同家族同位置的动作是否随背景变化构造监督，72 个正例、264 个负例。第十一轮扩展组另加历史归档中的 72 个正对和 72 个负对。第十二轮二分类目标改为是否需要澄清，模型输入仅为正文。

**F19　第十一轮的训练分界。** 对训练余弦 $s_i$ 的不同取值排序，候选集 $\mathcal T$ 包括最小值、相邻不同值中点和大于最大值的最小可表示浮点数。统计实际答对行数，平局取较高分界。

$$
\tau^*=\underset{\tau\in\mathcal T}{\operatorname{argmax}_{\rm lex}}
\left(\sum_i\mathbf1[\mathbf1(s_i\ge\tau)=b_i],\ \tau\right),
\qquad g_{\cos}(q,h)=s(q,h)-\tau^*.
\tag{F19}
$$

交叉训练得 $\tau^*=0.7000026606$，128/144。原相关性训练得 $\tau^*=0.7621038458$，291/336。后者类别不平衡，目标为正确总数，并未按类等权。它和 F11 的 5% 约束不同，也不属于正式校准。[cut 和 fit](../scripts/validate_evidence_gate.py)。

**F20　决定是否使用背景。** 第十轮的澄清并集为 $\hat y_{\rm union}=C$ 若正文或字符模型任一选 $C$，否则保留正文预测。令 $a^q$ 为正文或该并集的动作，$a^h$ 为仅从背景得到的动作。对至少一个有效相关性条件构成的集合 $J$，定义

$$
u_i=\mathbf1[h_i\ne\varnothing]\prod_{j\in J}\mathbf1[g_j(i)\ge0],
\qquad
a_i=\begin{cases}a_i^h,&u_i=1,\\a_i^q,&u_i=0.\end{cases}
\tag{F20}
$$

代码中两个分数取最小值后与 0 比较，等价于要求两者同时非负。`both` 为正文和扩展联合条件，`task_cos` 为正文和交叉训练余弦条件。背景动作在本轮来自第十轮固定预测。两组在独立长面板同为 51/72，但绑定验证分别为 118/384 与 72/384。[第十轮](../scripts/validate_context_dispatch.py)和[第十一轮](../scripts/validate_evidence_gate.py)。

**F21　只允许补充澄清。** 第十二轮以第十一轮 `both` 作为基线。$g_C$ 是按 F18 训练的缺参分数。

$$
a_i'=\begin{cases}
C,&u_i=0\ \land\ g_C(q_i)\ge0,\\
a_i,&\text{其余情况}.
\end{cases}
\tag{F21}
$$

已经使用背景的条目不再改判，已有澄清也不会撤回。时间词只用于训练覆盖审计，不是 $g_C$ 的人工规则。C 组在原长增加 41 个正确澄清，但在独立长把 27 个正确检索改成错误澄清。[intervene](../scripts/validate_missing_arguments.py)。

## 6　评价指标、误差和不确定性

**F22　混淆矩阵与宏平均。** 行是真值，列是预测。原始分类用 $\hat y_i$，策略评价用 $a_i$，两者分别统计。记 $H_i=\mathbf1[a_i=y_i]$，$n_k=\sum_l M_{kl}$，$\hat n_k=\sum_l M_{lk}$。

$$
\begin{aligned}
M_{kl}&=\sum_i\mathbf1[y_i=k,a_i=l],&\mathrm{Acc}&=\frac{\sum_i H_i}{N},\\
P_k&=\frac{M_{kk}}{\hat n_k},&R_k&=\frac{M_{kk}}{n_k},\\
F_{1,k}&=\frac{2M_{kk}}{n_k+\hat n_k},&
F_{1,\mathrm{macro}}&=\frac13\sum_{k\in\{K,S,C\}}F_{1,k}.
\end{aligned}
\tag{F22}
$$

这里 $P_k$ 问模型选该动作时有多少选对，$R_k$ 问应当选该动作时有多少选对。[早期分类代码](../src/enterprise_router/evaluate.py)在零分母时将对应指标置 0，这是前文空分母原则的历史例外。当前协议中无支持的比率不参与达标认定。

**F23　策略风险。** 按[最终动作协议](../src/enterprise_router/protocol.py)把 tool 合并至 $S$，缺失、拒绝和执行失败保留在分母。$F_i$ 是是否使用回退的标记，$U_i$ 是最终落入失败类别或被标为未完成的标记。回退成功时 $F_i=1$ 仍可有 $U_i=0$。

$$
\begin{aligned}
E_{S\to K}&=M_{SK}/n_S,& E_{C\to K}&=M_{CK}/n_C,\\
E_{\neg K\to K}&=(M_{SK}+M_{CK})/(n_S+n_C),&
E_{S\to C}&=M_{SC}/n_S,\\
r_{\rm fallback}&=\sum_i F_i/N,&r_{\rm unfinished}&=\sum_i U_i/N.
\end{aligned}
\tag{F23}
$$

非检索误触发率按参考条数加权。对照项目门槛时，$R_K\ge0.95$，$R_S,R_C\ge0.90$，上述误判及回退、未完成各项上限为 0.10，以未舍入值比较。离线动作重放没有调用实际工具，不能据此填写端到端未完成率或成本。

**F24　整题成功与任一触发。** $B_m=\{r:m_r=m\}$，$V_i$ 表示待考察的事件，如一次回退。全部子项都对才算整题正确。

$$
H_r=\prod_{i\in I_r} H_i,\quad
A=\frac1R\sum_r H_r,\quad A_m=\frac1{|B_m|}\sum_{r\in B_m}H_r,\quad
E_{\rm any}=\frac1R\sum_r\left(1-\prod_{i\in I_r}(1-V_i)\right).
\tag{F24}
$$

总体与 $m=2,4,8$ 三桶分别检查 80% 目标。第十二轮 C 组原长为 $(18+9+6)/(27+27+26)=33/80$，子项为 $(120+121+41)/370=282/370$。二者不可互换。见[逐题计算](../scripts/validate_template_transfer.py)。

**F25　同一问题下的条件对照。** 一组 $G$ 可有两条、三条或四条配套记录。对一组预测发生变化、全组正确分别计数。两条时按真值是否变化分开报告。$D$ 为某一类对照的组集合。若输入表示 $x$ 完全相同，计 $n_{xk}$ 为该表示对应真值 $k$ 的次数。

$$
\begin{aligned}
A_D&=\frac1{|D|}\sum_{G\in D}\prod_{i\in G}H_i,&
V_D&=\frac1{|D|}\sum_{G\in D}\mathbf1[|\{a_i:i\in G\}|>1],\\
A_{\rm lookup}^{*}&=\frac1N\sum_x\max_k n_{xk}.
\end{aligned}
\tag{F25}
$$

动作改变也可能两条都错。稳定组的改变是误切换，焦点组还要看三次是否全对。只看末问的确定性分类器在 24 个三种真值各一次的焦点组上最多对 24/72。上界用真值事后计算，不能用于构造预测。[成对诊断](../scripts/audit_dialogue_shortcuts.py)与[多项统计](../scripts/validate_evidence_gate.py)。

**F26　配对差与精确检验。** 两个方案先对齐 ID、请求、执行类型和参考标签。$G$ 为从错到对数，$L$ 为从对到错数，$d=G+L$。错误改为另一错误单列。按整题比较时，把 $H_i$ 替换为 $H_r$，分母改为 $R$。

$$
\Delta=\frac1N\sum_i(H_i^{\rm new}-H_i^{\rm old})=\frac{G-L}{N},
\qquad p_{\rm exact}=\min\left(1,\;2^{1-d}\sum_{j=0}^{\min(G,L)}{d\choose j}\right).
\tag{F26}
$$

[比较程序](../scripts/audit_research_comparisons.py)只在每个观测来自不同家族时给出双侧精确 McNemar 描述性结果。零假设下不一致对的两种方向等可能。第十一轮 both 相对 task 的子项净增 $(47-8)/336$，整题净增 $(23-3)/72$。72 题仅来自 24 个家族，不能当作 72 次独立试验报告显著性。

**F27　比例区间与家族自助法。** 独立二项比例 $\hat p=s/n$ 的 Wilson 区间取 $z=1.95996398454$。

$$
\mathrm{CI}_{W}=
\frac{\hat p+z^2/(2n)\ \pm\ z\sqrt{\hat p(1-\hat p)/n+z^2/(4n^2)}}{1+z^2/n}.
\tag{F27a}
$$

存在同一家族的多个观测时，设共有 $J$ 个家族，第 $j$ 个对分子与分母贡献 $u_j,v_j$。每次等概率有放回抽取 $J$ 个完整家族，$c_{bj}$ 为第 $b$ 次中家族 $j$ 被抽中的次数。

$$
\theta_b^*=\frac{\sum_j c_{bj}u_j}{\sum_j c_{bj}v_j},\qquad
\mathrm{CI}_{\rm family}=[Q_{0.025}(\theta^*),Q_{0.975}(\theta^*)].
\tag{F27b}
$$

[协议默认值](../src/enterprise_router/protocol.py)为种子 20260928，抽样 10,000 次。分母为零的重采样无效。家族少于 30 或有效次数不足 95% 时不报区间。将有效结果升序排列，在从零开始的位置 $(B_{\rm valid}-1)p$ 线性插值。配对差的 $u_j$ 可为负。[group_interval](../scripts/audit_research_comparisons.py)还将两端相等标为退化。家族内所有子项一起被抽取，最后用总分子除总分母。反复查看同一开发集带来的选择偏差不会被这些区间消除。

**F28　时延及调用预算。** 对同一计时范围的 $n$ 个耗时升序排列，序号从 1 开始。$T$ 为完成 $N$ 项的秒数，$\rho$ 为按请求分配的比例上限。

$$
P_{95}=t_{(\lceil0.95 n\rceil)},\qquad
v=N/T,\qquad B_{\max}=\lfloor\rho R\rfloor.
\tag{F28}
$$

[最近秩分位数](../src/enterprise_router/protocol.py)与 F27 的区间插值不同。每秒项数应注明是请求、子项还是编码文本。进程总时长、首次编码和后续批次分开报告。历史 10% 二次判断预算对应短请求 24/240、长请求 8/80，不是额外时间占比。仅给出分批总时长时不反推单请求 P95。

**F29　已有候选的理想选择上界。** 用 $H_{im}$ 表示候选 $m$ 在子项 $i$ 是否正确。已知答案时，整题只能选一个候选和逐项任选候选的上界分别为

$$
A^*_{\rm req}=\frac1R\sum_r\max_m\prod_{i\in I_r}H_{im},\qquad
A^*_{\rm item}=\frac1R\sum_r\prod_{i\in I_r}\max_m H_{im}.
\tag{F29}
$$

[四个既有候选](evidence/long-candidate-complementarity-development-2026-11-29.json)依次为 37/80、59/80。即使后者也少于目标 64/80。这仅限制这四个候选的组合，不限制后续新方法。

## 7　附录　候选生成模型选择分支

以下方法用于另外的模型筛选问题。它们没有参与第十一、十二轮的路由决策，也未在本轮启动认证。

**F30　约束下的成本排序。** 候选 $j$ 的质量、严重错误风险、P95 时延、成本为 $q_j,r_j,t_j,c_j$。只保留字段齐全且币种匹配的候选。

$$
\mathcal V=\{j:q_j\ge q_{\min},\ r_j\le r_{\max},\ t_j\le t_{\max}\},\qquad
j^*=\arg\min_{j\in\mathcal V}^{\rm lex}(c_j,-q_j,t_j,\mathrm{id}_j).
\tag{F30}
$$

可行集为空时放弃选择。[choose](../src/enterprise_router/candidate_selection.py) 使用字典序。公开结果的理想命中仅 81/120，低于所需 96/120，不能当作三路路由成绩。

**F31　分数校准。** 仅对已知质量结果 $y_i\in\{0,1\}$ 的行拟合，要求两类都存在。总体标准差为零时分母取 1。$\sigma$ 为 sigmoid。

$$
\begin{aligned}
z_i&=(s_i-\bar s)/\mathrm{sd}(s),\qquad p_i=\sigma(az_i+b),\\
\mathrm{BCE}&=-\frac1n\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)],\\
\mathrm{Brier}&=\frac1n\sum_i(p_i-y_i)^2,\qquad
\mathrm{ECE}_{10}=\frac1n\sum_{k=0}^{9}\left|\sum_{i\in B_k}(p_i-y_i)\right|.
\end{aligned}
\tag{F31}
$$

$B_k$ 按 $\min(9,\lfloor10p_i\rfloor)=k$ 分箱。对 $a=0,0.25,\ldots,8$ 分别用 45 次二分求使平均概率等于观测阳性率的 $b$，再选 BCE 最小的组合。另有直接按原分数排序的分支，不能把原始排序分数解释成概率。[校准与评价实现](../src/enterprise_router/candidate_calibration.py)。

**F32　家族覆盖下界与条件风险上界。** 在独立认证分区中，$J$ 个家族中有 $m$ 个被覆盖，其中 $f$ 个至少失败一次。定义单侧精确下界 $L(s,n,\gamma)$ 为下式的解 $\ell$，$s=0$ 时取 0。

$$
\begin{aligned}
\sum_{k=s}^n{n\choose k}\ell^k(1-\ell)^{n-k}&=\gamma,\\
C_{\rm lower}&=L(m,J,\alpha/2),\\
R_{\rm upper}&=1-L(m-f,m,\alpha/2).
\end{aligned}
\tag{F32}
$$

[认证实现](../src/enterprise_router/candidate_calibration.py)以 52 次二分求解，两项单侧界各分得一半错误预算。没有覆盖或已覆盖组含未知结果时，不给出可用于通过认证的风险上界。两项都满足预设要求才能通过。

## 8　追加误差分析和核对范围

**F33　同条件下单个字段改变时的异判率。** 第十二轮 C 组的事后分析只用已有文字。合并完全相同输入后，对某个字段 $j$，固定其余字段得到组 $g$。组中有 $n_g$ 种实际出现的不同输入，其中 $c_g$ 种被判为澄清。所有参考动作均为澄清。

$$
D_j=\frac{\sum_{g:n_g\ge2}c_g(n_g-c_g)}
{\sum_{g:n_g\ge2}\binom{n_g}{2}},\qquad
V_j=\frac{\sum_{g:n_g\ge2}\mathbf1[0<c_g<n_g]}{\sum_g\mathbf1[n_g\ge2]}.
\tag{F33}
$$

$D_j$ 按对计，$V_j$ 按组计。不足两种取值的组没有可比对，另报组数。各对可以重用同一输入，不能据此宣称统计显著或识别因果效应。[分析方案](../docs/plans/2026-12-12-missing-sensitivity.md)与[实验记录](evidence-and-missing-2026-12-12.md)。

### 复算与论文引用

- [可直接复制的 LaTeX](mathematical-methods.tex)按上文顺序导出，每式均有 `laya:Fxx` 标签。包含中文条件，建议放入已启用 ctex、amsmath、amssymb 的 XeLaTeX 文档。公式正文和程序均可定位到对应轮次。
- [核验程序](../scripts/verify_formula_records.py)逐式检查编号及 TeX 副本一致性。数值部分只覆盖部分公式。F01–F04 用独立给定的概率计算请求损失，F09–F10、F14–F16、F18 把截距显式加到设计矩阵，用增广最小二乘与原解法交叉检查。F27a 把上下界代回得分检验。纯数值用例不进入研究语料。
- F11a 从 64 对存档分数复算。F20–F26 的主要动作、改判、分组与整题统计从存档重新核数，F33 按原文字分组。F19 训练余弦只保存了分界和汇总，另用单元测试核查并列规则，不能声称已从逐条训练分数独立再算。其他公式为源码核读，未对全部历史实验重新训练或重做认证。
- 论文中引用数值时须一并标出实验组名、分区、样本单位、分子与分母、公式编号和证据路径。新增实验应在运行前写明沿用或新增的公式、适用条件、拟合范围和分界规则，运行后记录与实现的差异及负面结果。
