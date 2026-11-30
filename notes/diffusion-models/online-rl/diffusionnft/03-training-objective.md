# DiffusionNFT · 训练监督与模型更新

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

展开平方后，这个基础 loss 与上面的 $\mathcal L_{\mathrm{reg}}$ 只差一个与 $\theta$ 无关的项，二者对当前模型给出的梯度相同。实际训练还采用了自适应加权：将各分支速度换成 $\hat x_0^\pm=x_t-tv_\theta^\pm$，用各自停止梯度的平均绝对重建误差来归一化平方误差。因此，单目标 MSE 的等价关系适用于**基础 loss**。[论文 PDF](https://openreview.net/pdf/691a46df56cb17e89683ecf8cadc325bb8c7006b.pdf)

**一轮训练结束后**，用 EMA 更新旧模型参数：

```math
\theta_{\mathrm{old}}\leftarrow
\eta\,\theta_{\mathrm{old}}+(1-\eta)\theta.
```

旧模型在一轮内提供固定参照，梯度只更新当前模型。完成这一轮后，清空该轮数据，用更新后的旧模型重新生成候选、评分、加噪和训练。持续采集新数据使它成为 **online RL**；采用滞后的 EMA 模型采样，使默认训练具有 **off-policy** 性质。最终用于生成的是已经学到奖励引导的单个模型 $v_\theta$。[论文 PDF](https://openreview.net/pdf/691a46df56cb17e89683ecf8cadc325bb8c7006b.pdf)

---

[上一篇 · 速度场与优化方向](02-velocity-fields.md) ｜ [论文索引](../../../../README.md)
