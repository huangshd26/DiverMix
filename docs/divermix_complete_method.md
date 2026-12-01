# DiverMix 完整方法：Choice 非零候选、DPP 自适应子集选择与 Kernel 动态权重

论文标题：**DiverMix: Training-Free Adaptive LoRA Routing and Composition for Evolving Adapter Pools**

整理日期：2026-11-11（Asia/Shanghai）。

本文描述当前已经实现并冻结的方法，作为论文 Method 部分的中文技术底稿。DiverMix 是论文中的方法名称；对应的工程版本仍为 **jev-choice-dpp-kernel-tw075-v1**，不因本文命名而改变。

当前配置以[统一入口](../configs/jev_current_method.json)及[冻结参数](../configs/jev_choice_dpp_kernel_tw075_v1.json)为准。本文是新增的详细解释，不替换或修改冻结代码、配置、已有文档和实验记录。

## 1. 方法概览

DiverMix 针对每个请求依次回答三个问题：

1. **哪些专家值得进入候选集？** 使用 Jev Choice 对当前兼容池中的全部 Adapter 输出相关性概率，仅保留概率严格大于零的专家。
2. **哪些候选应共同参与，参与多少个？** 将请求相关性与 LoRA 有效更新方向构成的参数核结合，通过变数量 DPP 的近似 MAP 搜索得到子集。
3. **入选专家分别使用多大权重？** 在最终选集内计算各更新方向的条件新颖度，再映射为归一化融合权重。

最终在冻结基础模型上执行有效 LoRA 更新的加权求和，生成一次答案。

~~~mermaid
flowchart TD
    X["原始请求 x"] --> C["Jev Choice：全池相关性概率 p"]
    E["专家卡与公开模板描述"] --> C
    C --> P["严格保留 p_i 大于 0 的候选集合 C_x"]
    A["冻结的 LoRA 权重与兼容性信息"] --> G["离线：低秩因子精确 Gram"]
    G --> K["单位对角 Parameter Kernel K"]
    P --> Q["带下限的请求质量因子 q_i²"]
    Q --> L["请求 DPP 核 L_x = D_q K_C D_q"]
    K --> L
    L --> S["前向贪心及局部细化：得到 S_x 和 k(x)"]
    S --> N["最终选集内条件新颖度 nu"]
    K --> N
    N --> I["pi = nu / (1 + nu)"]
    I --> W["w = softmax(log pi / 0.75)"]
    S --> M["原生加权 LoRA 更新求和"]
    W --> M
    A --> M
    X --> Y["冻结 Base 加组合 LoRA：生成答案"]
    M --> Y
~~~

本文沿用“动态 top-k”作为直观说法，但其严格含义是 **自适应子集选择和数量选择**。算法既不预设 k，也不保证最终子集是 Choice 排序的前 k 名。因此论文中的正式术语建议使用 **adaptive subset selection** 和 **adaptive cardinality**。

## 2. 问题设定与记号

给定冻结基础模型 \(f_{\theta_0}\)、与其兼容的 LoRA 集合

\[
\mathcal A=\{a_1,\ldots,a_N\},
\]

以及请求 \(x\)，方法输出子集、数量和权重：

\[
S_x\subseteq\{1,\ldots,N\},\qquad
k(x)=|S_x|,\qquad
\boldsymbol w_x=\{w_i(x):i\in S_x\}.
\]

### 2.1 主要符号

|符号|含义|是否随请求变化|
|---|---|---|
|\(x\)|原始请求|是|
|\(d_i\)|专家的能力与接口描述|当前冻结池内固定|
|\(t=(\ell,m)\)|Transformer 层与目标模块的统一索引|否|
|\(A_i^t,B_i^t\)|第 i 个 LoRA 在模块 t 的低秩因子|否|
|\(s_i^t\)|Adapter 自身的 LoRA Scaling|否|
|\(\Delta W_i^t\)|有效参数更新 \(s_i^tB_i^tA_i^t\)|否|
|\(\phi_i\)|归一化完整更新向量的数学表示，不显式构造|否|
|\(G\)|完整有效更新的未归一化 Gram|否|
|\(K\)|归一化的 Parameter Kernel|否|
|\(p_i(x)\)|Choice 输出的相关性概率|是|
|\(\mathcal C_x\)|严格正概率候选集|是|
|\(q_i^2(x)\)|用于 DPP 选择的质量因子平方|是|
|\(L_x\)|结合请求质量和参数几何的 DPP L 核|是|
|\(S_x\)|最终入选子集|是|
|\(\nu_i(S_x)\)|相对于最终其余成员的条件新颖度|通过选集变化|
|\(\pi_i(S_x)\)|辅助 DPP 中的条件保留概率|通过选集变化|
|\(w_i(x)\)|实际融合系数|通过选集变化|

本文的 \(K\) 专指参数相似性 Gram 核，不是 DPP 文献中有时也记作 K 的边际概率核。当前选择使用的是 \(L_x\)，不能混淆二者。

### 2.2 当前实际资产

- Base：Llama-3.1-8B。
- Adapter 数量：193。
- LoRA rank：16；LoRA alpha：16。
- 目标模块：32 层中的 q_proj 和 v_proj，共 64 个模块。
- 当前原生 Scaling：\(s_i^t=\alpha/r=1\)。
- 当前验证的资产是同一 Base 下的普通线性 LoRA，不据此宣称已经支持跨 Base、DoRA 或任意异构资产。

公式使用一般的 N、rank 和 Scaling 表达；工程支持范围以上述冻结资产及执行器校验为准。

### 2.3 使用和不使用的信息

在线路由可以使用请求、专家描述、公开模板信息，以及冻结 LoRA 权重提取的参数几何。它不读取请求的真实任务标签、标准答案、基线预测、专家在该请求上的实测成绩或质量 Oracle。

“免训练、免标注”指不为路由与融合增加模型训练，并且每次在线决策不依赖标注样本；不表示 Base、LoRA、Jev 从未经过训练，也不表示开发和离线评测不使用有答案的 benchmark。

## 3. 离线构建 Parameter Kernel

这一阶段在请求处理之前完成。对同一个冻结池，所有请求共用同一份参数核。

### 3.1 有效更新才是比较对象

对每个模块 t：

\[
A_i^t\in\mathbb R^{r_i^t\times d_{\mathrm{in}}^t},
\qquad
B_i^t\in\mathbb R^{d_{\mathrm{out}}^t\times r_i^t},
\]

\[
\Delta W_i^t=s_i^tB_i^tA_i^t.
\]

比较对象是有效更新 \(\Delta W_i^t\)，而不是分别比较 A 或 B。不同因子分解可能代表同一个 BA，因此仅比较某个因子不等同于比较实际参数更新方向。

### 3.2 数学上的完整特征

将所有目标模块按固定顺序拼接：

\[
z_i=\operatorname{concat}_{t}
\left[\operatorname{vec}(\Delta W_i^t)\right],
\qquad
\phi_i=\frac{z_i}{\|z_i\|_2}.
\]

于是：

\[
G_{ij}=z_i^\top z_j
=\sum_t\langle\Delta W_i^t,\Delta W_j^t\rangle_F,
\]

\[
K_{ij}=\phi_i^\top\phi_j
=\frac{G_{ij}}{\sqrt{G_{ii}G_{jj}}}.
\]

这里的 \(\phi_i\) 是**隐式数学特征**。当前实现不显式展开和存储完整 \(\Delta W_i^t\)、\(z_i\) 或 \(\phi_i\)。

所有模块先累积内积，再做整条更新向量的归一化；不是先将每个模块分别归一化后平均。各模块求和系数均为 1，但原始更新范数不同的模块对总内积的贡献仍然不同。

### 3.3 通过低秩因子计算精确内积

利用矩阵内积恒等式：

\[
\boxed{
G_{ij}
=\sum_t s_i^t s_j^t
\left\langle
(B_i^t)^\top B_j^t,\,
A_i^t(A_j^t)^\top
\right\rangle_F
}
\]

两侧因子乘积的形状都是 \(r_i^t\times r_j^t\)。因此无需构造尺寸为 \(d_{\mathrm{out}}^t\times d_{\mathrm{in}}^t\) 的完整更新矩阵，即可得到完整更新的内积。

当前所有 Scaling 均为 1，构建代码在核实该资产设定后直接累加因子内积。公式保留一般 Scaling，是为了明确实际比较对象；不表示该冻结执行器会自动接受任意新配置。

这里的“精确”指没有随机投影或截断特征带来的近似；实际计算仍有浮点误差。当前构建采用 FP32 CUDA 矩阵乘法、关闭 TF32，并以 FP64 累积和归一化，另做独立 CPU FP64 锚点核验。

### 3.4 归一化与资产校验

\[
K_{ij}=\frac{G_{ij}}{\sqrt{G_{ii}G_{jj}}}.
\]

构建时检查非零且有限的更新范数，以及核的对称性、单位对角、半正定性和独立数值误差。当前保存：

- [原始 Gram](../reports/parameter_dpp_v1/parameter_gram.npy)；
- [归一化 Parameter Kernel](../reports/parameter_dpp_v1/parameter_kernel.npy)；
- [专家 ID 与矩阵行列映射](../reports/parameter_dpp_v1/adapter_registry.json)；
- [核验证记录](../reports/parameter_dpp_v1/kernel_validation.json)。

Adapter ID、权重、模块坐标和核行列顺序必须一致。不能只替换权重而继续复用旧核。

### 3.5 与随机投影 Sketch 的区别

历史构建脚本也计算了共享随机投影特征：

\[
Z_i^t=s_i^t(P^t)^\top B_i^t A_i^tR^t,
\]

并将其拼接、归一化，比较 8/16/32 维投影及不同随机种子的近似误差与选择稳定性。**这些 Sketch 仅用于诊断，当前主方法读取精确 Parameter Kernel。**

LoRA rank=16 与 Sketch 投影尺寸是两个不同概念，不能据 rank=16 将当前主核写成“16×16 随机投影核”。

## 4. Choice：全池判断与非零概率筛选

### 4.1 输入与专家描述

当前每个新请求使用一次全池 Choice 问题，包含全部 193 个独立 Adapter 选项。API 的请求状态只有原始请求 x；专家描述放在 Choice 选项中。

当前冻结描述包括：

- README 中的 Operation、Inputs、Output 等能力与接口说明；
- 公开的任务数据集或子集标识、模板名称；
- 未渲染的公开模板输入指令和输出表达式；
- 在来源明确时提供的答案选项定义。

这些是专家侧公开元信息，不是当前请求的真实任务标签或答案。公开模板与该 checkpoint 的映射也不等于已经实测确认的能力保证。未渲染的输出占位符不填入当前请求的标准答案。

当前 Choice 使用 Jev，实际锁定模型版本为 typesafe/jev-1.14-20261014。完整载荷、模型版本与响应按冻结协议保存。

### 4.2 输出与候选集

Choice 返回每个专家的概率：

\[
\boldsymbol p(x)=(p_1(x),\ldots,p_N(x)).
\]

有效响应必须具有完整的独立 ID、有限且合法的概率值，并满足冻结协议的概率和检查。当前流程保留 API 原始值，不额外 softmax 或重新归一化。

定义：

\[
\boxed{\mathcal C_x=\{i:p_i(x)>0\}.}
\]

这里是严格的非零筛选：

- \(p_i=0\)：不进入 DPP；
- \(p_i>0\)：进入候选，即使值很小；
- 不设置额外概率阈值、Top-20、Top-5 或累计概率截断；
- 不合并描述相近的专家，也不使用代表专家替换独立 ID；
- 不将接口失败或非法响应当成零概率。

Choice 返回的单个 choice 字段或 argmax 专家不是最终路由结果。当前方法使用完整概率向量。保存的概率排序用于解释；DPP 对候选按稳定 ID 顺序计算，以固定并列处理。

### 4.3 解释边界与缓存

Choice 概率是请求与公开专家接口的相关性证据，不是校准后的答对概率、组合收益或融合系数。被赋零概率的专家无法由后续 DPP 恢复。

在请求、问题、专家卡、模型与协议一致的命名空间内，可以复用成功 Choice 缓存；全量实验也复用了相同正文的结果。复用缓存不表示新请求无需 Choice，也不表示修改候选池后仍能复用旧概率。

## 5. 从 Choice 概率构造请求 DPP 核

### 5.1 带下限的质量因子

令：

\[
p_{\max}(x)=\max_{1\le i\le N}p_i(x).
\]

在正概率支持集内，采用：

\[
q_i^2(x)
=\rho\left[(1-\beta)+
\beta\left(\frac{p_i(x)}{p_{\max}(x)}\right)^\eta\right].
\]

当前固定：

\[
\rho=16,\qquad \eta=1,\qquad \beta=0.95,
\]

因此：

\[
\boxed{
q_i^2(x)=16\left[0.05+
0.95\frac{p_i(x)}{p_{\max}(x)}\right],
\quad i\in\mathcal C_x.
}
\]

实际 \(p_{\max}\) 来自全池概率，而不是在最终选集内重新求最大值。由于候选集包含全池所有正概率专家，候选内最大值与全池最大值相同。

### 5.2 三个参数的作用

|参数|当前值|作用|
|---|---|---|
|\(\rho\)|16|整体缩放选择质量，与行列式共同影响数量偏好|
|\(\eta\)|1|控制相对 Choice 概率的指数变换|
|\(\beta\)|0.95|控制概率差异与质量下限之间的折中|

对严格正概率候选：

\[
0.8<q_i^2\le16.
\]

0.8 是趋近零概率时的理论下限；它只作用于已经进入候选集的成员，绝不将 \(p_i=0\) 的专家重新引入。

下限的设计目的是减弱纯概率质量项对低概率候选的排除，使参数几何有机会参与筛选。它不是“低概率专家一定有效”的保证，也不保证概率分流或池扩展的影响完全消失。

这些 q 是 DPP 选择的质量代理，不是实际答案质量。它们与最终融合权重 w 是两个不同变量。

### 5.3 请求相关的 L 核

取候选子核：

\[
K_{\mathcal C}=K[\mathcal C_x,\mathcal C_x],
\qquad
D_q=\operatorname{Diag}(q_i:i\in\mathcal C_x),
\]

\[
\boxed{L_x=D_qK_{\mathcal C}D_q.}
\]

对任意候选子集 S：

\[
\det((L_x)_S)
=\left(\prod_{i\in S}q_i^2\right)\det(K_S).
\]

其中前者奖励请求相关性，后者反映所选归一化更新方向所张成的体积平方。大质量并不能补偿完全线性相关子集的零行列式。

## 6. DPP：自适应选择成员和数量

### 6.1 概率模型与实际优化目标

DPP 的 L-ensemble 分布为：

\[
\Pr_x(S)=\frac{\det((L_x)_S)}{\det(I+L_x)},
\qquad S\subseteq\mathcal C_x.
\]

当前实现**不从这个分布随机采样**，而是求近似最大后验子集：

\[
\boxed{
S_x\approx\arg\max_{S\subseteq\mathcal C_x}
\log\det((L_x)_S),\qquad k(x)=|S_x|.
}
\]

归一化分母对同一请求的所有子集相同，因此不参与 MAP 搜索。空集的行列式约定为 1、logdet 为 0；奇异子集的 logdet 视为负无穷。

不固定 k、不另设 Kmax，也不使用固定数量 k-DPP。当前是变数量 L-ensemble 的近似 MAP 选择。

### 6.2 为什么能抑制更新方向冗余

对两个单位特征，记 \(s=\phi_i^\top\phi_j\)：

\[
\det(K_{\{i,j\}})=
\det\begin{pmatrix}1&s\\s&1\end{pmatrix}=1-s^2.
\]

- \(s\approx1\)：近乎平行，行列式小；
- \(s\approx-1\)：近乎反平行，行列式同样小；
- \(s\approx0\)：近乎正交，两者较少重复相同的线性方向。

对多个专家，行列式考虑整体线性依赖，超出了逐对阈值去重。一个方向即使不与任何单个成员完全相同，也可能位于其他成员共同张成的空间内。

这里判断的是参数方向的非冗余，不是“不同任务标签”，也不是直接预测最终答案收益。反向更新在此也被视为线性方向冗余；这不等于证明它们在非负参数融合中的功能效果相同。

### 6.3 前向 Cholesky 贪心

从 \(S=\varnothing\) 开始。对每个尚未选择的候选 i，计算 Schur 残差：

\[
d_i(S)=(L_x)_{ii}
-(L_x)_{iS}((L_x)_S)^{-1}(L_x)_{Si}.
\]

当 S 为空时，\(d_i=q_i^2\)。行列式增益为：

\[
\frac{\det((L_x)_{S\cup\{i\}})}
{\det((L_x)_S)}=d_i(S),
\qquad
\Delta_i=\log d_i(S).
\]

每轮选择残差最大的候选 \(i^\star\)，仅在：

\[
d_{i^\star}(S)>1+10^{-10}
\]

时加入；否则停止。阈值是在判断行列式是否严格增加，不是额外设置的任务相关性阈值。

代入质量—几何分解：

\[
d_i(S)=q_i^2
\underbrace{\left[K_{ii}-K_{iS}K_S^{-1}K_{Si}\right]}_{\text{相对于当前已选成员的几何残差}}.
\]

因此，一个候选是否加入，同时由请求质量和它新增的参数方向决定。高概率但高度冗余的专家可能被排除；概率稍低但提供独立方向的专家可能入选。

实现通过 Cholesky 分解和线性求解计算上述残差，不直接形成显式逆矩阵。候选 ID 顺序固定，残差并列时选先出现者。

### 6.4 add/delete/1-swap 局部细化

前向贪心停止后，以其选集为初始解，迭代枚举：

1. add：加入一位未选候选；
2. delete：删除一位已选成员；
3. 1-swap：删除一位并加入一位。

对邻居重新计算 Cholesky logdet，选择相对于当前最佳值超过容差的改进：

\[
\tau=\log(1+10^{-10}).
\]

每次执行一个被接受的操作，再枚举新集合的邻域，直到没有超过容差的改进。固定遍历次序是 add、delete、swap，各自按稳定索引顺序；容差内保留先出现的解。

代码缓存已计算子集的目标值，不加入对角 jitter、不设置数量上限。奇异邻居视为负无穷，不通过正则化使其变成有效组合。

最终结果是所枚举邻域及数值容差意义下的局部最优解；不保证一般情况下的全局 MAP，更不保证任务质量最优。

### 6.5 数量和回退边界

当前最高概率专家的 \(q_i^2=16>1\)，因此在合法、非空候选的前提下，首个单成员加入必然具有正增益；当前主流程输出非空集合。

所以当前尚未实现可靠的 OOD 拒绝或 Base-only 质量判断。概率全零、候选为空、资产不匹配或数值失败会显式报错，不能写成“自动退回 Base”。

## 7. Kernel：从最终选集计算动态权重

DPP 已确定 S 后，权重阶段保留全部入选成员。它不会再次删除成员、调用 Score/Noul、评估候选生成答案或把 Choice 概率直接作为权重。

### 7.1 最终选集内的条件新颖度

取：

\[
K_S=K[S_x,S_x].
\]

对 \(i\in S_x\)，定义：

\[
\boxed{
\nu_i(S_x)
=K_{ii}
-K_{i,S_x\setminus\{i\}}
K_{S_x\setminus\{i\}}^{-1}
K_{S_x\setminus\{i\},i}
=\frac{1}{(K_S^{-1})_{ii}}.
}
\]

在单位对角核中：

\[
0<\nu_i\le1.
\]

从隐式特征空间看，\(\nu_i\) 是 \(\phi_i\) 投影到“其余全部已选更新方向的线性张成空间”之后剩余的平方范数：

- \(\nu_i\) 较大：其他成员较难线性重构该方向；
- \(\nu_i\) 较小：该方向较多地被其他成员覆盖。

这里的线性投影允许一般实数系数，最终 LoRA 融合却使用非负权重；因此该几何指标不能等同于实际非负融合的因果贡献。

### 7.2 为什么不能复用贪心加入时的残差

贪心阶段计算的是“相对于当时已选成员”的新颖度，依赖加入顺序。权重阶段计算的是“相对于最终其余全部成员”的新颖度。

例如，第一位加入时的几何残差必然为 1，但加入其他成员后，它可能被其中某些方向部分覆盖。因此权重必须在最终选集上统一重算。

### 7.3 数值实现

令：

\[
K_S=CC^\top
\]

为 Cholesky 分解，求解 \(U=C^{-1}\)，则：

\[
(K_S^{-1})_{ii}=\sum_r U_{ri}^2,
\qquad
\nu_i=\left(\sum_r U_{ri}^2\right)^{-1}.
\]

实现通过 Cholesky 和线性求解得到这些量，不显式展开参数更新，也不调用新的模型。分解失败或新颖度非法时显式报错，不静默换成等权。

### 7.4 辅助 DPP 条件保留概率

将新颖度映射为：

\[
\boxed{\pi_i=\frac{\nu_i}{1+\nu_i}.}
\]

其概率解释来自定义在最终选集 S 上、L 核为 \(L^{(w)}=K_S\) 的**辅助 DPP**。

条件于 \(S\setminus\{i\}\) 中其他成员全部保留，集合只剩“保留 i”和“不保留 i”两种情况，因此：

\[
\pi_i
=\frac{\det(K_S)}
{\det(K_S)+\det(K_{S\setminus\{i\}})}
=\frac{\nu_i}{1+\nu_i}.
\]

这里必须明确：

- 它是辅助核 \(K_S\) 的条件保留概率；
- 不是原请求质量加权核 \(L_x\) 的条件概率；
- 不是全池边际概率；
- 不是专家答对概率、校准效用或真实组合贡献。

原选择核的对应条件赔率为 \(q_i^2\nu_i\)。实现会使用它做选集一致性检查，但当前最终权重使用的是 \(\nu_i\)，不使用 \(q_i^2\nu_i\)。

### 7.5 固定温度映射为融合系数

当前固定权重温度：

\[
T_w=0.75.
\]

最终：

\[
\boxed{
w_i(x)
=\frac{\exp(\log\pi_i/T_w)}
{\sum_{j\in S_x}\exp(\log\pi_j/T_w)}
=\frac{\pi_i^{4/3}}{\sum_{j\in S_x}\pi_j^{4/3}}.
}
\]

数值实现先计算：

\[
u_i=\frac{\log\nu_i-\log(1+\nu_i)}{0.75},
\qquad
w_i=\frac{\exp(u_i-\max_j u_j)}
{\sum_j\exp(u_j-\max_j u_j)}.
\]

减去最大值只用于稳定计算，不改变数学结果。

所有已选成员均具有正权重，且总和为 1。温度变换改变权重集中程度，不重新采样、不再次删除成员，也不证明该权重是最优答案质量权重。权重温度与生成采样温度是两个不同参数。

### 7.6 “动态”的准确含义

请求通过 Choice 和 DPP 改变最终子集，选集变化再改变新颖度与权重：

\[
x\longrightarrow p(x)\longrightarrow S_x
\longrightarrow \nu(S_x)\longrightarrow w(S_x).
\]

权重阶段不再直接读取请求文本、描述或相关性分数进行新的语义判断。对同一冻结核，**相同选集得到相同权重**；改变 Choice 概率但保持选集不变，不改变最终权重。

此外有三个直接性质：

- 单成员选集：权重为 1；
- 两成员选集：单位对角核下两者新颖度均为 \(1-K_{12}^2\)，因此权重均为 1/2，即使 Choice 概率不同；
- 更多成员：当各成员相对于其余成员的几何关系不对称时，可以产生不同权重；相同新颖度仍产生相同权重。

## 8. 原生 LoRA 加权组合与生成

### 8.1 组合公式

对每个目标模块 t：

\[
\boxed{
W^t(x)=W_0^t+
\sum_{i\in S_x}w_i(x)s_i^tB_i^tA_i^t.
}
\]

在该模块输入激活 h 上：

\[
W^t(x)h=W_0^th+
\sum_{i\in S_x}w_i(x)s_i^tB_i^t(A_i^th).
\]

所有目标层和所有生成 token 共用同一组请求级权重。当前没有逐层重新决定权重，也没有 token 级动态 Gate。

### 8.2 rank 拼接实现

数学上可将加权更新写成：

\[
A_{\mathrm{cat}}^t=
\begin{bmatrix}
A_{i_1}^t\\ \vdots\\ A_{i_k}^t
\end{bmatrix},
\qquad
B_{\mathrm{cat}}^t=
\begin{bmatrix}
w_{i_1}s_{i_1}^tB_{i_1}^t&
\cdots&
w_{i_k}s_{i_k}^tB_{i_k}^t
\end{bmatrix},
\]

\[
B_{\mathrm{cat}}^tA_{\mathrm{cat}}^t
=\sum_{i\in S_x}w_is_i^tB_i^tA_i^t.
\]

当前使用这一完整求和路径，执行器参数为 fusion=False。由于当前每位专家 rank=16，拼接 rank 为 \(16k\)；不是将结果再次压缩为 rank=16。

A、B 分别平均再相乘会产生跨专家交叉项，不等于上述公式，因此不能用于描述当前方法。

### 8.3 核归一化与更新幅度必须区分

核阶段归一化是为了比较方向；实际组合保留每个 LoRA 的原生更新幅度及 Scaling。

当前没有：

- 用 \(\|z_i\|\) 除实际 LoRA 更新；
- 用 q 或 Choice 概率再次乘最终 w；
- 对单个专家做额外正交投影；
- 与等权进行额外插值；
- 删除权重较小的已选成员。

权重之和为 1，并不保证组合更新的范数固定；该范数仍由各专家原始幅度与相互方向共同决定。

### 8.4 精度和生成条件

参数核构建使用原始 FP32 因子与 FP64 累积；DPP 与 Kernel 权重的 NumPy 运算采用 FP64。执行时系数转换为 FP32，折入 B 分支后存为 BF16，Base 和生成 LoRA 均使用 BF16。因此数学等价性不表示所有打包方式的浮点结果逐位相同。

当前冻结评测生成设置为：输入上限 2048 tokens、最多生成 256 tokens、采样 temperature=0.6、top_p=0.9、top_k=50、EOS ID=128001。

这里生成器的 top_k=50 是 token 采样参数，与 DPP 的 Adapter 数量 k 完全无关。Choice 接收完整原始请求，生成端按其冻结设置处理输入长度。

## 9. 端到端伪代码

以下伪代码描述算法逻辑；资产验证、缓存、索引转换和数值错误处理由实际实现负责。

~~~text
离线输入：兼容 Adapter 的 A、B、Scaling、稳定 ID 和模块坐标

1. 核实资产、兼容性和坐标对应关系
2. 用低秩因子恒等式累积全池 Gram G
3. K[i,j] = G[i,j] / sqrt(G[i,i] * G[j,j])
4. 校验并保存 K、ID registry 与资产哈希

在线输入：请求 x、冻结专家描述、K、ID registry

1. p = Choice(x, 全部专家描述)
2. 校验完整概率结果；C = 按稳定 ID 排列的 {i | p[i] > 0}
3. 若输入非法或 C 为空：显式失败
4. pmax = max(p)
5. 对每个 i in C：
       q2[i] = 16 * (0.05 + 0.95 * p[i] / pmax)
6. L = diag(sqrt(q2)) * K[C,C] * diag(sqrt(q2))

7. S = 空集
8. 反复计算所有未选候选的 Schur 残差 d_i(S)：
       i = 残差最大者
       若 d_i(S) <= 1 + 1e-10：停止
       否则加入 i
9. 在 S 上反复搜索 add/delete/1-swap：
       接受超过 log(1+1e-10) 容差的 logdet 改进
       无可接受改进时停止
10. 将 S 的候选局部索引映射回全池 ID 和固定执行索引

11. KS = K[S,S]
12. 利用 Cholesky 计算 nu[i] = 1 / inv(KS)[i,i]
13. pi[i] = nu[i] / (1 + nu[i])
14. w = softmax(log(pi) / 0.75)
15. 校验全部权重为正、总和为 1、成员和索引一致

16. 对所有目标模块激活 sum_i w[i] * Scaling[i] * B[i] * A[i]
17. 使用原始请求执行一次正式生成
18. 保存 p、C、S、k、nu、pi、w、版本与生成记录
~~~

实际底层 DPP 选择函数仍会返回历史用的“选中 Choice 概率归一化权重”；当前完整流程不会采用该字段作为最终系数，而是由 Kernel 计算及温度映射覆盖。直接调用选择函数而遗漏后续权重步骤，不等于运行完整 DiverMix。

## 10. 可复核的三维数值示例

本节是算法说明用的合成示例，不是当前 193 专家池的实验结果。向量表示隐式更新方向，不表示额外使用了随机投影。

设：

|专家|Choice 概率|单位更新方向|
|---|---:|---|
|\(a_1\)|0.40|\((1,0,0)\)|
|\(a_2\)|0.30|\((0.8,0.6,0)\)|
|\(a_3\)|0.25|\((0,0,1)\)|
|\(a_4\)|0.05|\((1,0,0)\)|
|\(a_5\)|0|\((0,1,0)\)|

### 10.1 非零筛选和质量因子

\[
\mathcal C_x=\{a_1,a_2,a_3,a_4\},
\qquad
p_{\max}=0.40,
\]

\[
(q_1^2,q_2^2,q_3^2,q_4^2)=(16,\ 12.2,\ 10.3,\ 2.7).
\]

\(a_5\) 虽然拥有独立于 \(a_1\) 的方向，仍因零概率被排除，后续 DPP 不会恢复它。

### 10.2 DPP 选择

候选核：

\[
K_{\mathcal C}=
\begin{pmatrix}
1&0.8&0&1\\
0.8&1&0&0.8\\
0&0&1&0\\
1&0.8&0&1
\end{pmatrix}.
\]

贪心过程：

1. 首先选择 \(a_1\)，残差为 16；
2. 随后选择 \(a_3\)，其方向与 \(a_1\) 正交，残差为 10.3；
3. \(a_2\) 相对于二者的新颖度为 \(1-0.8^2=0.36\)，残差为 \(12.2\times0.36=4.392>1\)，因此加入；
4. \(a_4\) 与已选 \(a_1\) 完全同向，残差为 0，不加入。

局部细化没有接受新操作，最终：

\[
S_x=\{a_1,a_2,a_3\},\qquad k=3.
\]

该例中 \(\log\det((L_x)_S)\approx6.58451732\)。三个入选方向处于三维空间，行列式非零；不能把三个真正的二维向量画成非零体积的三成员选集。

### 10.3 最终新颖度和权重

\[
K_S=
\begin{pmatrix}
1&0.8&0\\
0.8&1&0\\
0&0&1
\end{pmatrix},
\qquad
\boldsymbol\nu=(0.36,\ 0.36,\ 1).
\]

\[
\boldsymbol\pi
\approx(0.26470588,\ 0.26470588,\ 0.5),
\]

\[
\boxed{
\boldsymbol w
\approx(0.23068385,\ 0.23068385,\ 0.53863231).
}
\]

因此组合为：

\[
W^t(x)=W_0^t+
0.23068385\,\Delta W_1^t+
0.23068385\,\Delta W_2^t+
0.53863231\,\Delta W_3^t.
\]

这个例子说明：Choice 概率最高的专家不一定获得最大融合权重；Choice 影响候选和选择质量，最终权重由入选集合的几何关系决定。该机制是否提高答案质量，需要真实任务评测，不能由例子本身推出。

## 11. 成本、缓存与失败处理

### 11.1 开销分解

|阶段|主要计算|是否调用模型或使用标签|
|---|---|---|
|离线核构建|读取 LoRA、低秩因子两两内积、归一化和验证|不训练、不需要标签|
|Choice|请求与全池描述的结构化判断|通常一次成功语义调用，不使用答案|
|DPP|候选子核、Cholesky 贪心和局部搜索|本地计算，无额外模型前向|
|Kernel 权重|最终选集 Cholesky、条件新颖度与 softmax|本地计算，无 Score/Noul|
|最终生成|冻结 Base 上的加权 LoRA 执行|一次正式生成|

N 个专家的完整核需要 \(O(N^2)\) 存储。DPP 的在线规模由正概率候选数 n 决定；局部细化每轮最多枚举 \(n+k(n-k)\) 个 add/delete/swap 邻居，当前实现对未缓存邻居重新分解子矩阵。不能将其描述为已经实现了最优复杂度的增量 DPP 求解器。

权重阶段约需 \(O(k^3)\) 的分解与求解。生成侧拼接 rank 随 k 增长，当前无硬 Kmax，所以“没有额外试生成”不等于“总成本与 k 无关”。

### 11.2 缓存适用范围

冻结核可跨请求复用；相同协议下的相同请求正文可复用 Choice 和路由结果。相同选集的权重在数学上相同，但不应据此声称当前所有路径都自动实现了完整的跨请求权重缓存。

修改专家池、卡片、模型版本、核、选择公式或温度后，必须建立新版本并重新核实缓存适用性。成功缓存避免已确认结果的重复计算；失败重试和未确认响应仍可能增加 API 尝试与实际费用，不能称 exactly-once 计费。

### 11.3 失败语义

当前流程对模型漂移、缺失 ID、非法概率、资产哈希不匹配、核数值异常及权重不合法显式失败。它不会把失败伪装成：

- 零概率；
- 等权结果；
- Base-only 回退；
- 截断成较少专家；
- 更换模型后的同一冻结方法结果。

## 12. 动态 Adapter Pool 的范围

从算法结构上，专家由描述与权重定义，而不是由新训练的固定输出 Router 参数定义；兼容新专家原则上可以通过更新描述、registry 和参数核接入。

但当前冻结执行器显式限制 193 位专家，当前核与 ID 顺序也固定。因此必须区分：

|层面|当前状态|
|---|---|
|请求级动态成员、数量和权重|已经实现|
|不重训 Router 的方法设计|已经实现|
|任意专家池的自动增删和热更新|当前冻结执行器未完整实现|
|新增、删除、替换和冗余注入后的质量稳健性|需要独立动态池实验|

新增专家在数学上可通过计算它与旧专家的 Gram 行列更新核；删除专家可取子矩阵；替换专家需要重新计算相关行列。但这些是可扩展机制的说明，不等于当前已实现和验证了增量更新服务。

池变化还会改变 Choice 的选项上下文、概率分配和支持集。即使旧专家之间的核值不变，也不能假设原请求的路由结果和质量不变。

## 13. 当前参数与实现映射

### 13.1 固定参数

|项目|当前取值|
|---|---|
|候选集|\(p_i>0\)，无额外 Top-k 或概率阈值|
|参数核|完整有效更新的精确归一化 Gram|
|目标模块|全部 32 层 q_proj/v_proj，共 64 个|
|DPP 质量|\(\rho=16,\eta=1,\beta=0.95\)|
|选择算法|前向 Cholesky 贪心＋严格 add/delete/1-swap|
|贪心停止阈值|最大残差不超过 \(1+10^{-10}\)|
|局部 logdet 改进容差|\(\log(1+10^{-10})\)|
|固定数量或 Kmax|无|
|最终新颖度|\(\nu_i=1/(K_S^{-1})_{ii}\)|
|条件保留概率|\(\pi_i=\nu_i/(1+\nu_i)\)|
|最终权重|\(\operatorname{softmax}(\log\pi_i/0.75)\)|
|实际融合|原生有效更新加权和，rank 拼接，fusion=False|
|Score/Noul|当前主方法不使用|
|权重共享|同一请求所有目标层与生成 token 共享|
|可靠 Base-only 拒绝|未建立|

### 13.2 主要代码

|职责|实现|
|---|---|
|当前方法指针|[jev_current_method.json](../configs/jev_current_method.json)|
|完整冻结参数|[jev_choice_dpp_kernel_tw075_v1.json](../configs/jev_choice_dpp_kernel_tw075_v1.json)|
|专家 Choice 描述和单问题调用|[jev_specific_choice.py](../scripts/jev_specific_choice.py)|
|当前全量 Choice、缓存和输入审计|[jev_frozen_full20_choice.py](../scripts/jev_frozen_full20_choice.py)|
|离线精确 Gram 与 Sketch 诊断|[run_parameter_dpp_v1.py](../scripts/run_parameter_dpp_v1.py)，kernel 函数|
|基础前向贪心|[parameter_dpp.py](../scripts/parameter_dpp.py)，greedy_map 函数|
|质量下限和候选选择|[parameter_dpp_quality_floor.py](../scripts/parameter_dpp_quality_floor.py)，select 函数|
|add/delete/1-swap|[parameter_dpp_refinement.py](../scripts/parameter_dpp_refinement.py)，local_refine_map 函数|
|最终子核新颖度和辅助概率|[choice_kernel_weights.py](../scripts/choice_kernel_weights.py)，compute 的 kernel 分支|
|最终温度映射|[kernel_weight_temperature.py](../scripts/kernel_weight_temperature.py)，coefficients 函数|
|当前完整选择与权重衔接|[run_jev_frozen_full20_v3.py](../scripts/run_jev_frozen_full20_v3.py)，choose_and_weight 函数|
|当前 193 池执行器|[logo193_bf16_runtime.py](../scripts/logo193_bf16_runtime.py)|
|rank 拼接与 BF16 执行|[logo_bf16_runtime.py](../scripts/logo_bf16_runtime.py)|
|冻结方案离线核验|[verify_jev_final_method.py](../scripts/verify_jev_final_method.py)|

基础贪心函数的历史默认 rho=4，并不意味着当前方法使用 rho=4；当前质量下限包装函数明确指定 rho=16。类似地，历史选择函数返回的 Choice 权重也不代表当前最终融合权重。

以下命令仅核对冻结配置、依赖哈希和既有 1200 请求的选集/权重证据，不发起新的 API 或 GPU 生成：

~~~bash
OPENBLAS_NUM_THREADS=2 python3 scripts/verify_jev_final_method.py --verify
~~~

## 14. 论文表述与证据边界

可以将当前方法表述为：

> DiverMix 先根据请求与专家接口描述的相关性，构建具有非零 Choice 概率的候选集；随后结合请求质量因子与有效 LoRA 更新的精确参数核，通过变数量 DPP 的近似 MAP 搜索自适应确定成员及数量；最后根据最终选集的条件参数新颖度计算归一化权重，在冻结基础模型上执行原生 LoRA 更新的加权组合。整个在线路由与组合过程无需额外训练，也不读取标注答案。

写作时需要保留以下区别：

1. 相关性概率不等于单专家质量或组合收益。
2. 参数非冗余性不等于功能互补性已经被证明。
3. 自适应 k 不等于找到了答案质量最优 k。
4. 局部 MAP 不等于一般全局最优。
5. Kernel 条件保留概率不等于答对概率。
6. 动态权重通过选集依赖请求，不是在固定选集下再次判断语义贡献。
7. 算法运行无需标签不等于开发配置完全没有参考有标签评测。
8. 面向动态池的研究设定不等于当前冻结执行器已经完成任意动态池支持。

已有 1200 请求上的冻结结果及局限见[最终冻结方法](jev_kernel_tw075_frozen_method.md)。这些请求经过多轮开发比较、使用单个生成 seed；不能把既有结果视为新的独立泛化确认。本文不将当前全量队列的部分阶段进度写成已经完成的质量结论。

## 15. 相关文档

- [当前冻结方案与结果边界](jev_kernel_tw075_frozen_method.md)。
- [当前研究计划](Jev_DPP_Adaptive_LoRA_Composition_Research_Plan)。
- [最初的完整 DPP 设计与推导，历史归档](archive/Jev_DPP_Adaptive_LoRA_Composition_Research_Plan_before_score_20261106.md)。
- [Parameter DPP 首轮核与选择验证](parameter_dpp_v1.md)。
- [质量因子下限设计](parameter_dpp_quality_floor_v1.md)。
- [MAP 局部细化设计](parameter_dpp_map_refinement_v1.md)。
- [当前全池 Choice 输入协议](jev_choice_replaced20_v2_openrouter.md)。
- [当前全量实验协议](jev_frozen_full20_v3_experiment.md)。

涉及历史文件时，本文用其解释对应模块的实现来源；当前组合方式和超参数始终以本文件注明的冻结版本为准。
