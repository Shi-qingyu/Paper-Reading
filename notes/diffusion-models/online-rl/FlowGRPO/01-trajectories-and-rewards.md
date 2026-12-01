# Flow-GRPO · 去噪轨迹与 GRPO 损失

以提示词“四个杯子”为例，整条轨迹只在终点对图像打一次分。中间步的即时奖励为零，所以每一步去噪的未折扣回报都等于同一个终点奖励 $R_i$。训练时把 $R_i$ 在同一提示词的候选组内标准化，得到这条轨迹各步共用的优势 $A_i$。[去噪轨迹与终点奖励](https://arxiv.org/html/2505.05470v5#S3.SS0.SSS0.Px2) · [论文式 (4)](https://arxiv.org/html/2505.05470v5#S4.E4)

## 第一步　为什么用 ODE 能算优势，却算不出 GRPO 的单步密度比？

**目标**　组相对策略优化（GRPO）的一次更新需要两个量。优势 $A_i$ 衡量第 $i$ 张图在组内表现如何，密度比 $r_t^i$ 衡量新策略相对旧策略有多倾向于重现同一步动作。

**思路**　算优势时，只需固定提示词，换初始噪声就可能得到不同的终点奖励。算密度比时，还要固定带噪状态和已采动作，分别求出新旧策略给这个动作的条件密度。困难出在这里。

**怎么做**　固定本轮负责采样的旧策略 $\pi_{\mathrm{old}}$。对同一个 $c$，从独立初始噪声出发，采 $G$ 条去噪轨迹。给每个终点打分 $R_i=R(x_0^{(i)},c)$，按论文式 (4) 标准化。若组内标准差 $s_R>0$，则

```math
\bar R=\frac1G\sum_{i=1}^{G}R_i,\qquad
A_i=\frac{R_i-\bar R}{s_R},\qquad
\hat A_{i,k}=A_i\quad(k=1,\ldots,T).
```

回到“四个杯子”。论文的计数奖励是 $1-|N_{\mathrm{gen}}-N_{\mathrm{target}}|/N_{\mathrm{target}}$。假设四张图分别画出 **4、3、3、2** 个杯子，得分就是 **1、0.75、0.75、0.5**，均值为 **0.75**。按总体标准差计算，四条轨迹的优势依次为 $`+\sqrt{2},\,0,\,0,\,-\sqrt{2}`$。第一条的各步动作得到正反馈，最后一条得到负反馈，中间两条本轮的奖励梯度为零。若整组同分，便没有可用于区分候选的组内奖励信号。[论文式 (4)](https://arxiv.org/html/2505.05470v5#S4.E4) · [计数奖励定义](https://arxiv.org/html/2505.05470v5#S5.SS1.SSS0.Px1)

**有了优势，还缺密度比。** 取旧轨迹中的一步，记状态为 $s_k=(c,t_k,x_{t_k})$，实际走到的下一点为 $y=x_{t_{k-1}}$，其中 $t_{k-1}<t_k$。GRPO 要在**同一个 $(s_k,y)$** 上计算

```math
r_{t_k}^i(\theta)=\frac{p_\theta(y\mid s_k)}{p_{\mathrm{old}}(y\mid s_k)}.
```

这里的分子、分母都是单步条件密度，后文把这个比值简记为 $\rho_{i,k}$。看看确定性 ODE 能给出什么。记它从 $s_k$ 算出的下一点为 $F_\theta(s_k)$，以 Euler 步为例，

```math
\begin{aligned}
F_\theta(s_k) &= x_{t_k}+(t_{k-1}-t_k)\,v_\theta(s_k),\\
p_\theta(\cdot\mid s_k) &= \delta_{F_\theta(s_k)}.
\end{aligned}
```

这里 $\delta_z$ 表示全部概率质量都在 $z$ 上。旧模型必然走到 $y=F_{\mathrm{old}}(s_k)$。只要当前模型的预测稍有变化，它就会走到另一个点，给旧点 $y$ 的概率质量会从 1 跳到 0。这样的单步转移没有普通的连续密度，**因此无法按上式计算 GRPO 更新所需的可微密度比**。[论文式 (5)](https://arxiv.org/html/2505.05470v5#S4.E5) · [从 ODE 到 SDE](https://arxiv.org/html/2505.05470v5#S4.SS0.SSS0.Px2)

## 第二步　用 SDE 替代 ODE 采样，使单步密度比可算

**目标**　固定提示词和当前潜变量，让新旧策略都能给同一个已采下一点计算条件密度，这样 GRPO 就能算单步密度比。

**思路**　每步加入高斯噪声，同一状态就能走向不同的下一点。同时修正漂移，抵消噪声对样本分布的影响。在连续时间、速度场精确时，从相同的初始噪声分布出发，SDE 与 ODE 在每个时刻有相同的边缘分布。

**怎么做**　记原 ODE 的速度为 $v_t(x)$，噪声强度为 $\sigma_t$。从噪声端 $t=1$ 向数据端 $t=0$ 去噪时，Flow-GRPO 使用的反向 SDE 为

```math
\mathrm dX_t
=\left[v_t(X_t)+\frac{\sigma_t^2}{2t}
\bigl(X_t+(1-t)v_t(X_t)\bigr)\right]\mathrm dt
+\sigma_t\,\mathrm d\bar W_t .
```

方括号内是修正后的漂移，最后一项是反向时间的布朗噪声。实际采样时，用网络预测速度。在 $\sigma_t>0$ 的去噪步上，用 Euler–Maruyama 离散化就得到第三步要用的条件高斯密度。[论文式 (7)–(9)](https://arxiv.org/html/2505.05470v5#S4.E7) · [附录中的完整推导](#附录-从-ode-到-sde-的推导)

## 第三步　从单步 SDE 算出 GRPO loss 的每一项

**目标**　给定一条已经采到的转移，以及这张终图在同组候选中的优势，算出这一步对训练损失的贡献。

**思路**　SDE 给出下一潜变量的条件分布。当前策略和旧策略给同一个已采动作的密度之比，决定这个动作在更新时的权重。当前策略与冻结参考策略的 KL，衡量两者在这个状态下的转移分布相差多远。将密度比、第一步得到的优势和 KL 放在一起，就得到完整的 GRPO loss。

### 由速度算出单步高斯的均值和方差

**怎么做**　固定当前状态 $s=(c,t,x_t)$，记速度网络的输出为 $v_\theta(s)=v_\theta(x_t,t,c)$。把这个速度代入第二步的反向 SDE，得到漂移

```math
b_\theta(s)
=v_\theta(s)+\frac{\sigma_t^2}{2t}\left[x_t+(1-t)v_\theta(s)\right].
```

记下一时刻为 $t'=t+\Delta t$。去噪时 $\Delta t<0$，所以这一步的平均位移是 $\Delta t\,b_\theta(s)$。加上布朗噪声，得到 Euler–Maruyama 的单步采样式

```math
x_{t+\Delta t}
=x_t+\Delta t\,b_\theta(s)+\sigma_t\sqrt{|\Delta t|}\,\xi,
\qquad \xi\sim\mathcal N(0,I).
```

给定 $s$ 后，前两项确定，唯一的随机量是这一步独立采样的标准高斯噪声 $\xi$。因此 **下一潜变量的条件分布** 为

```math
\boxed{
x_{t+\Delta t}\mid s \;\sim\; \mathcal N\!\left(\mu_\theta(s),\,q_t I\right).
}
```

**均值**由当前潜变量加上确定性的漂移位移得到。**协方差**等于噪声系数的平方乘以单位矩阵。把两项分别写开，

```math
\begin{aligned}
\mu_\theta(s)
&=\mathbb E[x_{t+\Delta t}\mid s]=x_t+\Delta t\,b_\theta(s)\\
&=x_t+\Delta t\left[
v_\theta(s)+\frac{\sigma_t^2}{2t}\bigl(x_t+(1-t)v_\theta(s)\bigr)
\right],\\
\mathrm{Cov}(x_{t+\Delta t}\mid s)
&=q_t I=\sigma_t^2|\Delta t|\,I.
\end{aligned}
```

所以每个坐标的条件方差都是 $q_t=\sigma_t^2|\Delta t|$，标准差为 $\sigma_t\sqrt{|\Delta t|}$，不同坐标之间的条件协方差为零。论文在 $0<t<1$ 时取 $\sigma_t=a\sqrt{t/(1-t)}$，此时 $q_t=a^2t|\Delta t|/(1-t)$。SD3.5-M 实验取 $a=0.7$。起点 $t=1$ 处，作者的代码用网格中的第二个时刻计算 $1-t$ 这一分母，以保持噪声有限。[论文式 (8)–(9)](https://arxiv.org/html/2505.05470v5#S4.E8) · [作者的 SDE 采样实现](https://github.com/yifan123/flow_grpo/blob/fc412d22e69ef6870eeea0bbff29ba19797df677/flow_grpo/diffusers_patch/sd3_sde_with_logprob.py#L36-L59)

### 对同一个动作打两次分，得到密度比

取第 $i$ 条轨迹、第 $k$ 步旧策略实际采到的下一潜变量 $y=x_{t'}$。设每个潜变量有 $d$ 个坐标，单步策略的联合对数密度为

```math
\ell_\theta(y\mid s)
=\log\pi_\theta(y\mid s)
=-\frac{d}{2}\log(2\pi q_t)-\frac{\|y-\mu_\theta(s)\|^2}{2q_t}.
```

1. **Rollout 时算分母。** old 就是生成本轮轨迹时的模型，包含当时的 LoRA 权重。它先预测速度并算出 $\mu_{\mathrm{old}}$，再从高斯采出 $y$，随即把旧对数密度 $\ell_{\mathrm{old}}(y\mid s)$ 与这条转移一起存下。下一轮重新采样时，以更新后的模型作为新的 old。[作者的采样与缓存代码](https://github.com/yifan123/flow_grpo/blob/fc412d22e69ef6870eeea0bbff29ba19797df677/scripts/train_sd3.py#L618-L662)
2. **训练时算分子。** 从缓存读出同一个 $s$ 和 $y$。用当前网络对 $x_t,t,c$ 做一次前向，算出 $\mu_\theta$，把已采的 $y$ 代入上面的密度函数，得到 $\ell_\theta(y\mid s)$。新旧策略共用 $q_t$，所以相减时高斯归一化常数消去。[作者的策略更新代码](https://github.com/yifan123/flow_grpo/blob/fc412d22e69ef6870eeea0bbff29ba19797df677/scripts/train_sd3.py#L844-L876)

```math
\begin{aligned}
\log\rho_{i,k}
&=\ell_\theta(y\mid s)-\ell_{\mathrm{old}}(y\mid s)\\
&=\frac{\|y-\mu_{\mathrm{old}}(s)\|^2-\|y-\mu_\theta(s)\|^2}{2q_t},\\
\rho_{i,k}&=\exp\!\left(\ell_\theta(y\mid s)-\ell_{\mathrm{old}}(y\mid s)\right).
\end{aligned}
```

若新均值更靠近 $y$，则 $\rho_{i,k}>1$。对这批数据做第一次参数更新前，密度比为 1，但分母已经固定，分子仍然对 $\theta$ 有梯度。上式按论文写联合密度。作者的 SD3 代码对潜变量各维的对数密度取平均，因此代码中的 log ratio 等于此处的 log ratio 除以 $d$。[论文式 (5)](https://arxiv.org/html/2505.05470v5#S4.E5) · [作者的对数密度实现](https://github.com/yifan123/flow_grpo/blob/fc412d22e69ef6870eeea0bbff29ba19797df677/flow_grpo/diffusers_patch/sd3_sde_with_logprob.py#L59-L73)

### 用终点优势和密度比算出裁剪后的策略收益

奖励来自终图。对同一提示词的 $G$ 张终图打分，设奖励均值和标准差为 $\bar R,s_R$。组内有分差时，第 $i$ 条轨迹的各步共享同一个优势 $A_i=(R_i-\bar R)/s_R$。整组同分时取零优势。分别用原始密度比和裁剪后的密度比乘以 $A_i$，取较小值作为单步策略收益。超参数 $\varepsilon$ 决定裁剪范围。

```math
C_{i,k}
=\min\!\left(\rho_{i,k} A_i,\;
\mathrm{clip}(\rho_{i,k},1-\varepsilon,1+\varepsilon)A_i\right).
```

回到“四个杯子”。画对四个的轨迹具有正优势，提高已采动作的密度会增加收益，直到比值达到 $1+\varepsilon$。只画出两个的轨迹具有负优势，降低已采动作的密度会增加收益，直到比值降到 $1-\varepsilon$。越过各自有利的一侧后，这一项的收益不再增加。[论文式 (4)–(5)](https://arxiv.org/html/2505.05470v5#S4.E4)

这个标量如何更新速度网络？单步高斯给出 $\nabla_{\mu_\theta}\ell_\theta=(y-\mu_\theta)/q_t$。裁剪尚未生效时，收益对均值的梯度等于这个向量乘以 $\rho_{i,k}A_i$。正优势使均值靠近当时采到的 $y$，负优势把均值推向相反方向。均值又由 $v_\theta$ 算出，梯度就沿着这条关系传到速度网络。

### 由参考高斯算出 KL，合成要最小化的 loss

ref 是整个 RL 训练期间冻结的预训练基座。给它输入同一个 $s$，按相同的 SDE 算出 $\mu_{\mathrm{ref}}$。当前策略和参考策略的协方差都是 $q_t I$。把两者的对数密度相减，再对当前高斯下所有可能的下一点 $Y$ 取平均，就得到闭式 KL

```math
\begin{aligned}
D_{i,k}
&=D_{\mathrm{KL}}\!\left(\pi_\theta(\cdot\mid s)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid s)\right)\\
&=\frac{\mathbb E_{Y\sim\pi_\theta(\cdot\mid s)}
  \left[\|Y-\mu_{\mathrm{ref}}\|^2-\|Y-\mu_\theta\|^2\right]}{2q_t}
=\frac{\|\mu_\theta-\mu_{\mathrm{ref}}\|^2}{2q_t}.
\end{aligned}
```

最后一个等号用到了 $\mathbb E[Y-\mu_\theta]=0$。因此 ratio 需要给**已经采到的动作**打分，而 KL 只需当前与参考两个均值。在作者的 LoRA 实现中，临时关闭适配器就能得到参考预测。[论文式 (9) 后的 KL 推导](https://arxiv.org/html/2505.05470v5#S4.Ex3) · [作者的参考策略实现](https://github.com/yifan123/flow_grpo/blob/fc412d22e69ef6870eeea0bbff29ba19797df677/scripts/train_sd3.py#L844-L876)

用超参数 $\beta$ 控制 KL 惩罚，最后对一个提示词下的 $G$ 条轨迹、每条 $T$ 个转移取平均。将论文式 (5) 的最大化目标取负，得到交给优化器**最小化**的损失

```math
\boxed{
\mathcal L_{\mathrm{GRPO}}(\theta)
=\frac{1}{GT}\sum_{i=1}^{G}\sum_{k=1}^{T}
\left[-C_{i,k}+\beta D_{i,k}\right].
}
```

至此，一条训练记录里的 $s,y,\ell_{\mathrm{old}},A_i$ 都已在采样与评分阶段确定。更新时只需用当前网络算 $\mu_\theta$，启用 KL 时再用冻结基座算 $\mu_{\mathrm{ref}}$，就能求出这条记录的 loss。[论文式 (5)](https://arxiv.org/html/2505.05470v5#S4.E5)

## 附录 从 ODE 到 SDE 的推导

固定提示词 $c$，简记 $p_t(x)=p_t(x\mid c)$，用 $v_t(x)$ 表示精确速度场。论文用 $t=0$ 表示数据端，用 $t=1$ 表示噪声端。

### 先沿时间递增的方向，求出漂移修正项

原 ODE 为 $`\mathrm dX_t=v_t(X_t)\,\mathrm dt`$。在位置 $x$，密度是 $p_t$，速度是 $v_t$，所以概率流是 $p_t v_t$。一个区域向外净流出的概率越多，区域里的概率就降得越快。这就是 ODE 的连续性方程

```math
\partial_t p_t=-\nabla\cdot(p_t v_t).
```

现在选一个只随时间变化的噪声强度 $\sigma_t$，把漂移留作未知函数 $f_t$，得到 SDE $`\mathrm dX_t=f_t(X_t)\,\mathrm dt+\sigma_t\,\mathrm dW_t`$，其中 $W_t$ 是标准布朗运动。漂移带来概率流 $p_t f_t$，布朗噪声带来从高密度流向低密度的概率流 $-\tfrac{\sigma_t^2}{2}\nabla p_t$。因此希望保持的 $p_t$ 还需满足 SDE 的密度演化方程（Fokker–Planck 方程）

```math
\partial_t p_t
=-\nabla\cdot(p_t f_t)+\frac{\sigma_t^2}{2}\nabla^2 p_t
=-\nabla\cdot\left(p_t f_t-\frac{\sigma_t^2}{2}\nabla p_t\right).
```

扩散项里的 $1/2$ 可以从一个短步看出来。长度为 $h$ 的一维纯噪声步，其位移 $\eta$ 均值为零，方差为 $\sigma_t^2h$。把新密度 $\mathbb E[p_t(x-\eta)]$ 作泰勒展开，取平均后一阶项消失，二阶项留下 $h\sigma_t^2 p_t''(x)/2$。各坐标的贡献相加，就得到上式的拉普拉斯项。

要让两种过程具有相同的密度演化，一个直接的选择是**令两者的概率流相等**。在 $p_t(x)>0$ 处移项，再除以 $p_t$，便得到所需的漂移

```math
\begin{aligned}
p_t f_t-\frac{\sigma_t^2}{2}\nabla p_t &= p_t v_t,\\
f_t &= v_t+\frac{\sigma_t^2}{2}\frac{\nabla p_t}{p_t}
     = v_t+\frac{\sigma_t^2}{2}\nabla\log p_t.
\end{aligned}
```

噪声造成多大的扩散流，额外漂移就补回多大的反向流。这里的 $\nabla\log p_t$ 叫作 **score**，指向密度增大的方向。从同一个初始分布出发，在密度和速度足够光滑时，这个构造保持每个时刻的边缘分布。[论文附录 A，式 (10)–(17)](https://arxiv.org/html/2505.05470v5#A1.E10)

### 生成沿时间递减，为什么论文式 (7) 带负号？

让去噪时钟 $\tau=1-t$ 从 0 递增到 1，并记 $Y_\tau=X_{1-\tau}$。随着 $\tau$ 增加，ODE 速度变成 $-v_t$，当前密度仍是 $p_t$。把刚推得的规则用在这个时钟上，漂移就是“去噪方向的 ODE 速度加上 score 修正”。再用 $\mathrm d\tau=-\mathrm dt$ 换回论文的 $t$，得到

```math
\begin{aligned}
\mathrm dY_\tau
&=\left[-v_t(Y_\tau)+\frac{\sigma_t^2}{2}\nabla\log p_t(Y_\tau)\right]\mathrm d\tau
  +\sigma_t\,\mathrm dW_\tau,\\
\mathrm dX_t
&=\left[v_t(X_t)-\frac{\sigma_t^2}{2}\nabla\log p_t(X_t)\right]\mathrm dt
  +\sigma_t\,\mathrm d\bar W_t,\qquad t:1\to 0 .
\end{aligned}
```

第二行就是论文式 (7)，其中 $\bar W_t$ 表示反向时间的布朗运动。走一个长度为 $h>0$ 的去噪步时，时间增量是 $-h$，所以 score 项对实际位移的贡献是 $+h\sigma_t^2\nabla\log p_t/2$，仍然朝向高密度处。噪声增量的协方差则是 $\sigma_t^2hI$。[论文式 (7)](https://arxiv.org/html/2505.05470v5#S4.E7)

### 用已有的速度网络算出 score

采样时只知道当前潜变量和网络预测的速度。对于 rectified flow，score 可以从训练时的线性插值推出。设干净样本 $x_0$ 与噪声 $\epsilon$ 独立，平方误差下的最优速度为 $v_t$，则

```math
x_t=(1-t)x_0+t\epsilon,\qquad \epsilon\sim\mathcal N(0,I),\qquad
v_t(x)=\mathbb E[\epsilon-x_0\mid x_t=x,c].
```

先看 $0<t<1$。给定 $x_0$ 时，带噪变量 $x_t$ 服从均值为 $(1-t)x_0$、协方差为 $t^2I$ 的高斯分布，所以它的条件 score 是 $-(x-(1-t)x_0)/t^2=-\epsilon/t$。在观测到 $x_t=x$ 后，对所有可能的 $x_0$ 取条件平均，就得到边缘 score。又因为 $\epsilon=x_t+(1-t)(\epsilon-x_0)$，其中的条件平均噪声可以用速度表示

```math
\begin{aligned}
\mathbb E[\epsilon\mid x_t=x,c] &= x+(1-t)v_t(x),\\
\nabla_x\log p_t(x)
&=-\frac{\mathbb E[\epsilon\mid x_t=x,c]}{t}
=-\frac{x+(1-t)v_t(x)}{t}.
\end{aligned}
```

把这个结果代回反向 SDE，两个负号相消，就得到论文式 (8) 的漂移

```math
v_t(x)-\frac{\sigma_t^2}{2}\nabla\log p_t(x)
=v_t(x)+\frac{\sigma_t^2}{2t}\left[x+(1-t)v_t(x)\right].
```

右边只用到 $x,t,\sigma_t$ 和原来的速度场。实际采样时，用网络预测 $v_\theta(x,t,c)$ 代替 $v_t(x)$，再离散化，就得到下一步的高斯策略。网络近似和有限步长会引入误差，严格的边缘分布相等是连续时间下的理论结果。[论文附录 A，式 (22)–(29)](https://arxiv.org/html/2505.05470v5#A1.E22)

---

[论文索引](../../../../README.md) ｜ [下一篇 · 策略更新与少步采样](03-policy-update-and-sampling.md)
