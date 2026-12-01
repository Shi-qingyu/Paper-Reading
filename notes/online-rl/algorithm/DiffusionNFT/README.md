# DiffusionNFT · 从终点奖励到速度场更新

DiffusionNFT 要解决的问题是：**奖励模型只给最终生成结果一个分数 $R$，我们怎样用这个标量，教扩散模型在某个带噪状态 $s=(x_t,t,c)$ 上改变它预测的速度向量？**

它的思路是先回答**速度应该往哪里改**，再回答**训练时用什么监督**。前者通过比较高分和低分样本的速度场，得到理论方向 $\Delta(s)$；后者把这个方向写成一个条件期望，于是每条样本都能提供一个可计算的回归标签。[Cosmos Lab](https://research.nvidia.com/labs/cosmos-lab/diffusionnft/)

## 第一步　生成候选，把原始奖励转成相对优势

**目标**　确定同一个 prompt 下，旧模型生成的哪些结果相对更好，哪些相对更差。

**思路**　用旧模型生成一组候选。每个候选与组内平均水平的分差，决定它提供正反馈还是负反馈。

**具体实现**　将当前模型 $v_\theta$ 和旧模型 $v_{\mathrm{old}}$ 初始化为同一个预训练模型。给定 prompt $c$，用 $v_{\mathrm{old}}$ 从不同初始噪声生成 $K$ 个干净终点 $x_0^{(1)},\ldots,x_0^{(K)}$。奖励模型分别给出原始分数 $R_i$，然后计算

```math
\bar R=\frac1K\sum_{i=1}^K R_i,\qquad
A_i=\mathrm{clip}\left(\frac{R_i-\bar R}{Z_c},-1,1\right),\qquad
r_i=\frac{1+A_i}{2}.
```

后面始终使用这三个符号：

| 符号 | 含义 | 用途 |
|---|---|---|
| $R_i$ | 原始奖励 | 衡量生成结果的表现 |
| $A_i\in[-1,1]$ | 带符号的相对优势 | 决定样本速度残差以什么符号、多大权重进入监督 |
| $r_i\in[0,1]$ | 正分支权重 | 正分支用 $r_i$，负分支用 $1-r_i$ |

$Z_c>0$ 是缩放因子，论文给出的一种选择是全局奖励标准差。一个样本恰好达到组均值时， $A_i=0$， $r_i=0.5$。这一轮训练只需保存 $(c,x_0^{(i)},r_i)$，后面会对终点重新加噪。[论文第 3.3 节](https://arxiv.org/html/2509.16117v2#S3.SS3)

## 第二步　用 $r$ 和 $1-r$ 定义正、负样本分布

**目标**　先在干净样本空间里说明，什么叫“比旧模型更好的分布”。

**思路**　对旧模型生成的同一批样本做两种加权。按 $r$ 加权，高分样本占比增加，得到正分布 $p_+$。按 $1-r$ 加权，低分样本占比增加，得到负分布 $p_-$。

**具体推导**　固定 prompt $c$，记旧分布下的平均正权重为 $\mu=\mathbb E_{\mathrm{old}}[r\mid c]$。在总体分布的写法下，

```math
p_+(x_0\mid c)=\frac{r(x_0,c)}{\mu}\,p_{\mathrm{old}}(x_0\mid c),
\qquad
p_-(x_0\mid c)=\frac{1-r(x_0,c)}{1-\mu}\,p_{\mathrm{old}}(x_0\mid c).
```

为什么值得朝 $p_+$ 学？直接算它的平均奖励：

```math
\mathbb E_{p_+}[r\mid c]
=\frac{\mathbb E_{\mathrm{old}}[r^2\mid c]}{\mu}
=\mu+\frac{\mathrm{Var}_{\mathrm{old}}(r\mid c)}{\mu}.
```

只要同一 prompt 下的 $r$ 有变化，正分布的平均 $r$ 就高于旧分布。**这给了我们第一个明确目标：提高模型生成高分样本的概率。** 实现时保留软权重即可，每条样本可以同时对两个分支作贡献。[论文第 3.1 节](https://arxiv.org/html/2509.16117v2#S3.SS1)

## 第三步　从 $p_+$ 和 $p_-$ 推导最优速度场 $v_+$ 和 $v_-$

**目标**　把终点分布的差异转成扩散模型能够学习的量：**在同一个带噪状态 $s$ 上，正、负分布各自对应什么速度？**

**思路**　普通 flow matching 的平方误差最优解是速度标签 $u$ 的条件均值。换到正、负分布之后，只需分别求按 $r$ 和 $1-r$ 加权的条件均值。

**具体推导**　采用以下 rectified flow 约定。对旧模型生成的终点 $x_0$，独立重采噪声 $\epsilon\sim\mathcal N(0,I)$，在训练时刻 $t$ 构造

```math
x_t=(1-t)x_0+t\epsilon,\qquad
u=\epsilon-x_0,\qquad
s=(x_t,t,c).
```

这里 $u$ 是单条训练样本已知的速度标签。下面的期望都在旧模型终点与重新加噪构成的联合分布下计算。**固定 $s$ 时，固定的是 $x_t,t,c$；所有能够产生这个 $x_t$ 的 $(x_0,\epsilon)$ 都参与平均。** [论文第 2.1 节](https://arxiv.org/html/2509.16117v2#S2.SS1)

先看正分支。设模型在这个 $s$ 上输出向量 $a$，它要最小化

```math
L_+(a)=\mathbb E\!\left[r\|a-u\|^2\mid s\right].
```

对 $a$ 求导并令其为零：

```math
0=2\mathbb E[r(a-u)\mid s]
=2\left(a\,\mathbb E[r\mid s]-\mathbb E[ru\mid s]\right).
```

令 $\alpha(s)=\mathbb E[r\mid s]$。解出 $a$，再对负分支把权重换成 $1-r$，就得到

```math
\boxed{
v_+(s)=\frac{\mathbb E[ru\mid s]}{\alpha(s)},
\qquad
v_-(s)=\frac{\mathbb E[(1-r)u\mid s]}{1-\alpha(s)}.
}
```

这里考虑两个分支都有权重的状态，即 $0<\alpha(s)<1$。第二步的 $\mu$ 是**整个 prompt** 的平均权重，这一步的 $\alpha(s)$ 是**给定当前带噪状态**后的平均权重。[论文正文](https://arxiv.org/html/2509.16117v2)

## 第四步　说明 $v_+-v_{\mathrm{old}}$ 和 $v_{\mathrm{old}}-v_-$ 都是优化方向

**目标**　解释为什么正样本可以提供“该往哪里走”的信息，负样本也能提供同一个方向的信息。

**思路**　先把 $v_+$ 和 $v_-$ 合起来，看普通平均速度位于哪里。

**具体推导**　把第三步两个式子分别乘回分母，再相加：

```math
\begin{aligned}
\alpha v_+ +(1-\alpha)v_-
&=\mathbb E[ru\mid s]+\mathbb E[(1-r)u\mid s]\\
&=\mathbb E[u\mid s].
\end{aligned}
```

右边严格等于对旧模型终点重新加噪时的最优 flow-matching 速度。**在 NFT 的理想推导中，令 $v_{\mathrm{old}}(s)=\mathbb E[u\mid s]$**。于是

```math
v_{\mathrm{old}}=\alpha v_+ +(1-\alpha)v_-.
```

实际旧网络与这个理论条件均值可以存在差距。以下关于三者共线的推导采用上述理想假设。[论文正文](https://arxiv.org/html/2509.16117v2)

现在分别做两次减法：

```math
\begin{aligned}
\underbrace{v_+-v_{\mathrm{old}}}_{\text{从旧速度靠近正分支}}
&=(1-\alpha)(v_+-v_-),\\[3pt]
\underbrace{v_{\mathrm{old}}-v_-}_{\text{从旧速度远离负分支}}
&=\alpha(v_+-v_-).
\end{aligned}
```

当 $v_+\ne v_-$ 时，两者都是 $v_+-v_-$ 的正倍数。**因此， $v_+-v_{\mathrm{old}}$ 和 $v_{\mathrm{old}}-v_-$ 都可以作为优化方向。它们的长度可能不同，但方向相同。** 这正是 NFT 能同时利用正、负反馈的依据。[论文第 3.2 节](https://arxiv.org/html/2509.16117v2#S3.SS2)

## 第五步　定义共同的优化方向 $\Delta$

**目标**　把上一步的两个方向写成同一个向量。

**思路**　正分支的方向带有系数 $1-\alpha$，负分支的方向带有系数 $\alpha$。给两者分别乘上另一个系数，它们的方向和长度就都相同了。

**具体推导**

```math
\begin{aligned}
\alpha(v_+-v_{\mathrm{old}})
&=\alpha(1-\alpha)(v_+-v_-),\\
(1-\alpha)(v_{\mathrm{old}}-v_-)
&=\alpha(1-\alpha)(v_+-v_-).
\end{aligned}
```

论文将这个共同向量定义为

```math
\boxed{
\Delta(s)
=\alpha(v_+-v_{\mathrm{old}})
=(1-\alpha)(v_{\mathrm{old}}-v_-).
}
```

到这里，已经回答了**理论上希望旧模型往哪里改**。接下来的困难是，训练时能观测到一条样本的奖励和速度标签，却无法直接读出这个状态的 $v_+$、 $v_-$ 或 $\Delta(s)$。[论文第 3.2 节](https://arxiv.org/html/2509.16117v2#S3.SS2)

## 第六步　把 $\Delta$ 写成单样本监督的条件期望

**目标**　找到一个每条训练样本都能算出来的标签，使它在给定 $s$ 时平均起来，恰好给出理论优化方向。

**思路**　把第三步得到的 $v_+$、 $v_-$ 的条件期望公式，分别代入第五步对 $\Delta$ 的两种写法。

**具体推导**　从正分支出发：

```math
\begin{aligned}
\Delta
&=\alpha(v_+-v_{\mathrm{old}})\\
&=\mathbb E[ru\mid s]-\mathbb E[r\mid s]\,v_{\mathrm{old}}(s)\\
&=\mathbb E\!\left[r\bigl(u-v_{\mathrm{old}}(s)\bigr)\mid s\right].
\end{aligned}
```

从负分支出发：

```math
\begin{aligned}
\Delta
&=(1-\alpha)(v_{\mathrm{old}}-v_-)\\
&=\mathbb E[1-r\mid s]\,v_{\mathrm{old}}(s)-\mathbb E[(1-r)u\mid s]\\
&=\mathbb E\!\left[-(1-r)\bigl(u-v_{\mathrm{old}}(s)\bigr)\mid s\right].
\end{aligned}
```

把两式相加。左边是 $2\Delta$，右边同一个速度残差的系数是 $r-(1-r)=2r-1=A$，因此

```math
\boxed{
2\Delta(s)
=\mathbb E\!\left[A\bigl(u-v_{\mathrm{old}}(s)\bigr)\mid s\right].
}
```

**这一步把理论接到了训练数据上。** 对一条样本， $A$ 来自组内评分， $u=\epsilon-x_0$ 来自前向加噪， $v_{\mathrm{old}}(s)$ 来自一次旧模型预测。于是 $A(u-v_{\mathrm{old}}(s))$ 可以直接计算；在上述理想假设下，它是 **$2\Delta(s)$ 的单样本无偏估计**。同一 prompt 的 $K$ 个候选用来估计相对奖励，每条候选重新加噪后各自提供速度监督。[论文正文](https://arxiv.org/html/2509.16117v2)

## 第七步　让小写 $\delta_\theta$ 学到大写 $\Delta$，并更新旧模型

**目标**　把理论优化方向学进当前模型 $v_\theta$，让它下一轮可以生成新的候选。

**思路**　定义当前模型相对旧模型已经发生的速度变化：

```math
\delta_\theta(s)=v_\theta(s)-v_{\mathrm{old}}(s).
```

**大写 $\Delta$ 表示希望模型怎么改，小写 $\delta_\theta$ 表示模型实际改了多少。** 第六步已经给出了监督信号，所以可以用 $A(u-v_{\mathrm{old}})$ 回归 $\beta\delta_\theta$，其中 $\beta>0$ 控制改变量的尺度。

**具体实现**　先看最容易理解的基础回归形式：

```math
\mathcal L_{\mathrm{reg}}
=\mathbb E\!\left[
\left\|\beta\delta_\theta(s)
-A\bigl(u-v_{\mathrm{old}}(s)\bigr)\right\|^2
\right].
```

平方误差回归的理想最优预测是标签的条件均值，因而

```math
\boxed{
\beta\delta_\theta^*(s)=2\Delta(s),
\qquad
v_\theta^*(s)=v_{\mathrm{old}}(s)+\frac{2}{\beta}\Delta(s).
}
```

这就精确说明了“**让小写 delta 拟合大写 delta**”：方向相同，尺度是 $2/\beta$。[论文正文](https://arxiv.org/html/2509.16117v2)

**论文将基础 loss 写成两个分支。** 在同一个 $s$ 上，用一次旧模型预测和一次当前模型预测，构造

```math
v_\theta^+=v_{\mathrm{old}}+\beta\delta_\theta,\qquad
v_\theta^-=v_{\mathrm{old}}-\beta\delta_\theta,
```

然后让两个分支拟合同一个速度标签 $u$：

```math
\mathcal L_{\mathrm{NFT}}
=\mathbb E\!\left[
r\|v_\theta^+-u\|^2+(1-r)\|v_\theta^--u\|^2
\right].
```

展开平方后，这个基础 loss 与上面的 $\mathcal L_{\mathrm{reg}}$ 只差一个与 $\theta$ 无关的项，二者对当前模型给出的梯度相同。实际训练还采用了自适应加权：将各分支速度换成 $\hat x_0^\pm=x_t-tv_\theta^\pm$，用各自停止梯度的平均绝对重建误差来归一化平方误差。因此，单目标 MSE 的等价关系适用于**基础 loss**。[论文第 3.3 节](https://arxiv.org/html/2509.16117v2#S3.SS3)

**一轮训练结束后**，用 EMA 更新旧模型参数：

```math
\theta_{\mathrm{old}}\leftarrow
\eta\,\theta_{\mathrm{old}}+(1-\eta)\theta.
```

旧模型在一轮内提供固定参照，梯度只更新当前模型。完成这一轮后，清空该轮数据，用更新后的旧模型重新生成候选、评分、加噪和训练。持续采集新数据使它成为 **online RL**；采用滞后的 EMA 模型采样，使默认训练具有 **off-policy** 性质。最终用于生成的是已经学到奖励引导的单个模型 $v_\theta$。[论文算法 1](https://arxiv.org/html/2509.16117v2#S3.SS3)

---

[论文索引](../../../../README.md)
