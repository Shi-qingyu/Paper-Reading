# Flow-GRPO · 从速度场到随机策略

## 第三步　给去噪过程加噪声，同时保持各时刻的边缘分布

**目标**　从同一个带噪状态出发，允许模型探索多个下一状态，同时保留预训练 flow 描述的图像分布。

**思路**　在 ODE 的每一步直接加高斯噪声，会让样本向四周扩散。Flow-GRPO 同时修正漂移，让样本在去噪方向上向高密度处移动，正好抵消随机扩散对密度的影响。修正量需要知道密度往哪里增大，而 rectified flow 的速度预测恰好包含这个信息。

**怎么做**　固定提示词 $c$。沿用第一篇的时间方向， $t=0$ 是数据， $t=1$ 是噪声。先看预训练时的线性插值与平方误差意义下的最优速度

```math
x_t=(1-t)x_0+t\epsilon,\qquad \epsilon\sim\mathcal N(0,I),\qquad
v^*(x,t,c)=\mathbb E[\epsilon-x_0\mid x_t=x,c].
```

想从速度得到密度的梯度，先观察 $\epsilon=x_t+(1-t)(\epsilon-x_0)$。固定 $x_t=x$ 取条件期望，就得到平均噪声 $`x+(1-t)v^*(x,t,c)`$。另一方面，给定 $x_0$ 时， $x_t$ 是方差为 $t^2 I$ 的高斯，条件对数密度对 $x$ 的梯度为 $-\epsilon/t$。对可能产生这个 $x$ 的干净样本取条件平均，便得到边缘密度的 **score**（对数密度梯度）

```math
\nabla_x\log p_t(x\mid c)
=-\frac{\mathbb E[\epsilon\mid x_t=x,c]}{t}
=-\frac{x+(1-t)v^*(x,t,c)}{t}.
```

记 $\sigma_t$ 为随机噪声的强度， $\mathrm d\bar W_t$ 为反向时间的布朗运动增量。原 ODE 是 $`\mathrm d x_t=v^*\,\mathrm dt`$。论文式 (7) 给出的反向时间随机微分方程（SDE）为

```math
\mathrm d x_t=
\left[v^*(x_t,t,c)-\frac{\sigma_t^2}{2}\nabla_x\log p_t(x_t\mid c)\right]\mathrm dt
+\sigma_t\,\mathrm d\bar W_t .
```

生成沿 $t$ 递减。走一个长度为 $h>0$ 的去噪步时，时间增量为 $-h$，所以漂移中的修正实际是沿对数密度增大的方向移动。按去噪方向计时，这一修正给密度带来的变化率是 $-\tfrac{\sigma_t^2}{2}\nabla\cdot(p_t\nabla\log p_t)$，恰好抵消噪声带来的 $+\tfrac{\sigma_t^2}{2}\nabla^2 p_t$，因为 $p_t\nabla\log p_t=\nabla p_t$。

**“相同”指在给定时刻 $t$ 观察整批样本时，它们服从相同的边缘分布。** 单条轨迹可以走不同的路，这正是探索的来源。这个结论以连续时间和精确的速度场为前提，实际网络 $v_\theta$ 与有限步采样给出近似。[论文式 (6)–(8)](2505.05470v5.pdf#page=5) · [附录 A 的密度推导](2505.05470v5.pdf#page=17)

## 第四步　把一步 SDE 写成可采样、可打分的高斯策略

**目标**　拿到同一状态 $s_k$ 和已经采下来的动作 $a_k$ 时，能计算新旧模型各自赋予它的对数密度。

**思路**　用速度网络 $v_\theta$ 代入上一步的 score 公式，一次网络前向就能算出漂移。把 SDE 离散一步，漂移决定高斯均值，噪声强度和步长决定方差。

**怎么做**　记当前状态为 $s=(c,t,x)$，下一时刻为 $t'=t-h$。把反向时间 SDE 的漂移和 Euler–Maruyama 离散化写在一起

```math
\begin{aligned}
b_\theta(s)
&=v_\theta(s)+\frac{\sigma_t^2}{2t}
   \left[x+(1-t)v_\theta(s)\right],\\
\mu_\theta(s)&=x-h\,b_\theta(s),\qquad q_t=\sigma_t^2 h,\\
x_{t'}&=\mu_\theta(s)+\sqrt{q_t}\,\xi,\qquad \xi\sim\mathcal N(0,I).
\end{aligned}
```

每一步独立采一次 $\xi$。论文取 $\sigma_t=a\sqrt{t/(1-t)}$（ $0<t<1$），其中 $a$ 控制探索强度，SD3.5-M 实验取 $a=0.7$。起点 $t=1$ 处，作者的采样代码用网格中的第二个时刻计算 $1-t$ 这一分母，以保持噪声有限。[论文式 (8)–(9)](2505.05470v5.pdf#page=5) · [作者的 SDE 采样实现](https://github.com/yifan123/flow_grpo/blob/main/flow_grpo/diffusers_patch/sd3_sde_with_logprob.py#L38-L61)

于是单步策略为 $\pi_\theta(\cdot\mid s)=\mathcal N(\mu_\theta(s),q_t I)$。新旧策略使用相同的噪声日程，因此评价**旧策略实际采到的同一个下一潜变量** $y=x_{t'}$ 时，高斯归一化常数在密度比中相消

```math
\boxed{
\log\frac{\pi_\theta(y\mid s)}{\pi_{\mathrm{old}}(y\mid s)}
=\frac{\|y-\mu_{\mathrm{old}}(s)\|^2-\|y-\mu_\theta(s)\|^2}{2q_t}.
}
```

如果新均值更靠近 $y$，这个对数比就是正的，新策略更容易重现该步动作。采样时存下状态、动作和旧对数密度，更新时固定这份记录，用当前网络重算均值即可。上式按论文使用整步动作的联合密度。对照作者代码时还有一个尺度差别，SD3 的实现对潜变量各维的对数密度取平均，所得 log 比值相当于上式除以潜变量维数。[论文式 (5)](2505.05470v5.pdf#page=4) · [作者的对数密度实现](https://github.com/yifan123/flow_grpo/blob/main/flow_grpo/diffusers_patch/sd3_sde_with_logprob.py#L57-L81)

---

[上一篇 · 去噪轨迹与终点奖励](01-trajectories-and-rewards.md) ｜ [论文索引](../../../../README.md) ｜ [下一篇 · 策略更新与少步采样](03-policy-update-and-sampling.md)
