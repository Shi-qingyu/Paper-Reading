# DiffusionNFT · 速度场与优化方向

## 第三步　从 $p_+$ 和 $p_-$ 推导最优速度场 $v_+$ 和 $v_-$

**目标**　把终点分布的差异转成扩散模型能够学习的量：**在同一个带噪状态 $s$ 上，正、负分布各自对应什么速度？**

**思路**　普通 flow matching 的平方误差最优解是速度标签 $u$ 的条件均值。换到正、负分布之后，只需分别求按 $r$ 和 $1-r$ 加权的条件均值。

**具体推导**　采用以下 rectified flow 约定。对旧模型生成的终点 $x_0$，独立重采噪声 $\epsilon\sim\mathcal N(0,I)$，在训练时刻 $t$ 构造

```math
x_t=(1-t)x_0+t\epsilon,\qquad
u=\epsilon-x_0,\qquad
s=(x_t,t,c).
```

这里 $u$ 是单条训练样本已知的速度标签。下面的期望都在旧模型终点与重新加噪构成的联合分布下计算。**固定 $s$ 时，固定的是 $x_t,t,c$；所有能够产生这个 $x_t$ 的 $(x_0,\epsilon)$ 都参与平均。** [论文 PDF](https://openreview.net/pdf/691a46df56cb17e89683ecf8cadc325bb8c7006b.pdf)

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

当 $v_+\ne v_-$ 时，两者都是 $v_+-v_-$ 的正倍数。**因此， $v_+-v_{\mathrm{old}}$ 和 $v_{\mathrm{old}}-v_-$ 都可以作为优化方向。它们的长度可能不同，但方向相同。** 这正是 NFT 能同时利用正、负反馈的依据。[论文 PDF](https://openreview.net/pdf/691a46df56cb17e89683ecf8cadc325bb8c7006b.pdf)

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

到这里，已经回答了**理论上希望旧模型往哪里改**。接下来的困难是，训练时能观测到一条样本的奖励和速度标签，却无法直接读出这个状态的 $v_+$、 $v_-$ 或 $\Delta(s)$。[论文 PDF](https://openreview.net/pdf/691a46df56cb17e89683ecf8cadc325bb8c7006b.pdf)

---

[上一篇 · 奖励与样本分布](01-rewards-and-distributions.md) ｜ [论文索引](../../../../README.md) ｜ [下一篇 · 训练监督与模型更新](03-training-objective.md)
