# DiffusionART · 从终点分布推导去噪速度的更新

同一个提示词下，模型生成了几段视频。评分器知道哪段更好，却只在成片上给出一个标量。怎样据此决定，一个中间状态上的去噪速度应该往哪边改？DiffusionNFT 从已评分的成品重新加噪，构造速度回归目标。DiffusionART 则先问一个只靠成品就能回答的问题：**如果让高奖励成品稍微更常见，整组终点的均值会向哪里移动？** [原论文](https://arxiv.org/html/2610.12572v1) · [本地 PDF](2610.12572v1.pdf)

## 一、DiffusionNFT 的困境：实际预测与理想速度之间有偏差

### 1. 同一状态上，模型预测的是哪个量，训练标签又来自哪里？

固定提示词 $c$。旧模型先生成干净终点 $x_0$，评分器给出 $R(x_0,c)$。NFT 再独立抽取一份新噪声 $\epsilon$，构造带噪状态 $s_t=(x_t,t,c)$ 和单样本速度标签。沿用论文的去噪方向约定，

```math
x_t=(1-t)x_0+t\epsilon,\qquad u_t=x_0-\epsilon.
```

固定 $s_t$ 时，可能有许多对 $(x_0,\epsilon)$ 经过同一个 $x_t$。平方损失下的理想预测是这些标签的条件期望。训练网络在同一状态上的实际输出记作 $v_{\rm old}$。两者之差是论文分析的起点：

```math
\mu(s_t)=\underbrace{\mathbb E_{\rm old}[u_t\mid s_t]}_{v_{\rm fwd}^{\rm old}(s_t)},
\qquad
v_{\rm old}(s_t)=v_{\rm rvs}^{\rm old}(s_t)=v_{\theta_{\rm old}}(s_t),
\qquad
e(s_t)=\mu(s_t)-v_{\rm old}(s_t).
```

*fwd* 指用旧终点**正向加噪**来构造期望，两个速度都按去噪方向来比较。即使原模型训练时也拟合 $x_0-\epsilon$，这里的期望来自**它自己生成的终点分布**，实际预测未必等于这个理想值。冻结模型会固定 $e$，但无法保证 $e=0$。真正的问题是：**这个偏差会怎样进入本应提高奖励的更新？** [论文 §3.1](https://arxiv.org/html/2610.12572v1#S3.SS1)

### 2. 正、负分支的奖励方向相同，偏差却只能部分抵消

把终点奖励处理成权重 $r\in[0,1]$。NFT 用 $r$ 给旧分布加权得到 $p_+$，用 $1-r$ 加权得到 $p_-$。固定 $s_t$，以下期望均以该状态为条件。记 $q=\mathbb E[r]$，并假设 $0<q<1$。两个分布诱导的理想速度就是加权平均：

```math
v_{\rm fwd}^{+}=\frac{\mathbb E[ru_t]}{q},
\qquad
v_{\rm fwd}^{-}=\frac{\mathbb E[(1-r)u_t]}{1-q}.
```

把分母乘回来，**朝高分均值靠近**与**沿远离低分均值的方向移动**，会得到同一个向量。这就是 Lemma 1：

```math
q(v_{\rm fwd}^{+}-\mu)
=(1-q)(\mu-v_{\rm fwd}^{-})
=\mathbb E[ru_t]-q\mu
=\underbrace{\operatorname{Cov}(r,u_t\mid s_t)}_{g(s_t)}.
```

如果模型从理想速度 $\mu$ 出发，单用任一分支就能得到正确的奖励方向 $g$。实际起点却是 $v_{\rm old}$。要看出差别，直接把 $v_{\rm old}=\mu-e$ 代入两支的更新方向：

```math
\begin{aligned}
\mathcal F_+ &=q(v_{\rm fwd}^{+}-v_{\rm old})=g+qe,\\
\mathcal F_- &=(1-q)(v_{\rm old}-v_{\rm fwd}^{-})=g-(1-q)e,\\
\mathcal F_{\rm NFT} &=\mathcal F_++\mathcal F_-=\boxed{2g+(2q-1)e}.
\end{aligned}
```

Proposition 1 的 $\mathcal F$ 是**起点处对速度输出求得的负梯度**，已按常数缩放并对样本取条件平均。两支的奖励作用同向相加，沿 $e$ 的作用方向相反。若当前状态 $q=0.7$，联合更新仍会留下 $0.4e$。按提示词把奖励居中，并不能让每个中间状态都恰好有 $q=0.5$。这解释了图 2(a) 的现象：在作者的消融中，单用任一分支都会崩溃，合用后才开始有效学习，但模型仍会收到一部分与提高奖励无关的更新。[Lemma 1、Proposition 1 与图 2](https://arxiv.org/html/2610.12572v1#S3.SS1)

### 3. EMA 提供回拉，但回拉强度仍需按任务调节

NFT 的单样本速度目标是 $v_{\rm tgt}=v_{\rm old}+(2r-1)(u_t-v_{\rm old})/\beta$，其中 $\beta>0$。令 $h=u_t-v_{\rm old}$，再令 $d=v_\theta-v_{\rm old}$ 表示当前预测已经偏离旧预测多远。展开回归损失，便能看到 Proposition 2 中的回拉项来自哪里：

```math
\begin{aligned}
\ell_{\rm NFT}
&=\beta^2\left\|d-\frac{2r-1}{\beta}h\right\|^2+\mathrm{const}\\
&=-2\beta(2r-1)\langle d,h\rangle+\beta^2\|d\|^2+\mathrm{const},\\
-\nabla_{v_\theta}\ell_{\rm NFT}
&=2\beta(2r-1)h-2\beta^2d .
\end{aligned}
```

最后一项把当前预测往旧预测拉回，论文称为 *restoration*。注意两个差值：$e$ 衡量**旧预测和理想期望的差距**，会干扰奖励方向；$d$ 衡量**本次训练相对旧预测走了多远**，决定回拉。在纯 on-policy、每批一次更新的设置下，每步开始时 $d=0$，奖励项仍有梯度，回拉却为零。图 3(a) 中，即使合用正负分支，训练后期仍然崩溃。[Proposition 2 与图 3(a)](https://arxiv.org/html/2610.12572v1#S3.SS2)

EMA 用 $\theta_{\rm old}\leftarrow\eta\theta_{\rm old}+(1-\eta)\theta$ 维护一个跟随较慢的旧模型，让损失可以向滞后的预测回拉。图 3(b) 保留 EMA 采样，只移除损失里的旧预测参照，训练仍然崩溃。反过来，作者关闭 EMA，把同一批数据拆开连续更新两次，第二次仍用原参照，这时 $d$ 可以非零；模型在观察期内稳住了，但作者报告 NFT 的训练慢了 15.2 倍。图 3(c) 显示，在该实验里，各样本的奖励梯度在参数空间互相抵消，回拉反而占了上风。[图 3(b–d)](https://arxiv.org/html/2610.12572v1#S3.SS2)

因此 ART 需要同时回答两个问题。**第一，能否直接估出奖励方向，让 $e$ 从一开始就不进入目标？第二，能否保留回拉，又不用针对每个任务调节 EMA 的滞后？** 数学上能从损失推出回拉机制，合适的 $\eta$ 却是实验结果。例如 NFT 在 OCR 上把保留率上限从默认的 0.5 调到 0.999。[论文 §3.2](https://arxiv.org/html/2610.12572v1#S3.SS2)

## 二、DiffusionART 的改进：从奖励加权的终点分布构造训练目标

### 1. 构造 $p_\tau$，把“偏向高分”变成一个能求导的问题

NFT 已经有偏向高分的 $p_+$。ART 更巧妙的一步是引入**连续的加权强度** $\tau$。固定提示词 $c$，从本轮模型实际生成的终点分布 $p_{\rm old}$ 出发，定义

```math
p_\tau(x_0\mid c)
=\frac{e^{\tau R(x_0,c)}p_{\rm old}(x_0\mid c)}
       {\mathbb E_{\rm old}[e^{\tau R}\mid c]}.
```

当 $\tau=0$，恰好回到当前分布。若候选 A 比 B 得分高，那么相对于 $\tau=0$，A 对 B 的概率比会乘上 $e^{\tau(R_A-R_B)}$。这样，“让好样本更常出现”就有了明确含义，还可以问一个更容易估计的问题：**从零开始轻轻增加 $\tau$，终点均值的第一个变化是什么？**

令 $M(\tau)=\mathbb E_{p_\tau}[x_0\mid c]$，以下用 $\mathbb E_0$ 简写当前终点分布下给定 $c$ 的期望。对分子和归一化分母一起求导，就是 Lemma 2：

```math
\begin{aligned}
M(\tau)&=\frac{\mathbb E_0[x_0e^{\tau R}]}{\mathbb E_0[e^{\tau R}]},\\
M'(0)&=\mathbb E_0[x_0R]-\mathbb E_0[x_0]\,\mathbb E_0[R]
      =\boxed{\operatorname{Cov}_{p_{\rm old}}(R,x_0\mid c)}.
\end{aligned}
```

分子求导得到 $\mathbb E_0[x_0R]$，分母求导扣掉 $\mathbb E_0[x_0]\mathbb E_0[R]$。因此，**只用已有终点及其黑盒评分，就能估计一个偏向高分的终点位移方向**。无需从新分布采样、选择一个有限的 $\tau$，也无需对评分器求梯度。这是 $p_\tau$ 的构造对训练最有价值的地方。[Lemma 2、式 (5) 与证明](https://arxiv.org/html/2610.12572v1#S4.SS1)

### 2. 从终点均值的导数，到可以优化的速度损失

先用同一提示词的 $K$ 个终点估计这个导数。$\bar R$ 和 $\bar x_0$ 分别是整组奖励和终点的均值。ART 用每个候选的中心化奖励乘它的中心化 latent，再用 latent 所有坐标的均方根统一尺度：

```math
C(c)=\frac1K\sum_{i=1}^{K}(R_i-\bar R)(x_0^{(i)}-\bar x_0),
\qquad
G(c)=\frac{C(c)}{\operatorname{RMS}(C(c))}.
```

奖励是标量，因此每个坐标 $C_j$ 都是奖励与第 $j$ 个 latent 分量的协方差，$G$ 与单个 latent 同形状。只有两个候选时尤其直观：若 A 胜过 B，则 $C=(R_A-R_B)(x_0^A-x_0^B)/4$，方向从 B 指向 A。若所有分数相同，则 $C=0$，本组没有奖励方向。[论文 §4.1 与 §4.4](https://arxiv.org/html/2610.12572v1#S4.SS1)

**从终点到速度，还要作一个设计选择。** Lemma 2 只刻画终点均值的局部变化。在线性 flow matching 中，去噪标签 $u_t=x_0-\epsilon$，重新加噪的 $\epsilon$ 独立于终点及其奖励，所以 $\operatorname{Cov}(R,u_t\mid c)=\operatorname{Cov}(R,x_0\mid c)$。这给出了**提示词层面**的速度方向。固定到某个中间状态 $s_t$ 之后，条件协方差可能不同。ART 选择把同一个 $G(c)$ 共享给该提示词的各个采样状态，并让每个状态从自己真实使用过的速度 $v^{(0)}(s_t)$ 出发。[论文 §4.1](https://arxiv.org/html/2610.12572v1#S4.SS1)

这样就能写出训练目标了。希望网络学到的**速度改变量**为 $v_\theta(s_t)-v^{(0)}(s_t)\approx G(c)$。把两侧的差做平方回归，得到冻结标签和加权目标：

```math
\begin{aligned}
v_{\rm tgt}^{\rm ART}(s_t)&=v^{(0)}(s_t)+G(c),\\
\mathcal L_{\rm ART}(\theta)
&=\mathbb E_{\text{rollout states}}\!\left[
  \frac{w(s_t)}D\left\|v_\theta(s_t)-v_{\rm tgt}^{\rm ART}(s_t)\right\|^2
  \right].
\end{aligned}
```

$D$ 是单个速度向量的坐标数，$w$ 是下文定义的状态权重。在本轮起点，目标减当前预测恰好等于 $G(c)$。**这里既达成了“让更新指向高分”的目的，又绕开了 NFT 的 $e$**，因为标签的基准就是缓存的实际旧速度。共享速度改变量也不等于每步都把样本平移一次 $G$：Euler 步长为 $h$ 时，直接贡献的位移只有 $hG$，后续还要在移动后的新状态上重新预测。[论文 §4.1–4.2](https://arxiv.org/html/2610.12572v1#S4.SS2)

### 3. 实现时，先在完整候选组上聚合，再拆训练批次

用本轮开始时的模型 $\theta^{(0)}$ 为每个提示词跑 $K$ 条 ODE 轨迹。每条保存终点、评分，以及选中时刻的 $(s_t,v^{(0)}(s_t))$。终点用于估方向，沿途缓存用于构造速度损失。下面是单个提示词的张量计算，第一维是候选维：

```python
# endpoints: [K, ...]；rewards: [K]。每个候选可以是整段视频的 latent。
with torch.no_grad():
    x = endpoints.float()
    r = rewards.float()
    centered_r = (r - r.mean()).reshape((len(r),) + (1,) * (x.ndim - 1))
    cov = (centered_r * (x - x.mean(dim=0))).mean(dim=0)
    direction = cov / cov.square().mean().sqrt().clamp_min(1e-8)
```

同一组中，高分和低分轨迹都使用同一个 $G(c)$。每个训练状态的 $v^{(0)}$、$G(c)$ 都在 rollout 后冻结，反传只更新当前预测 $v_\theta$。先用全组算 $G$，再把轨迹拆成两个等大的、不重叠的 minibatch。两批各自在自己的状态上回归预先确定的标签。以上沿用论文的去噪符号；作者代码的速度分支预测加噪方向，因此对应标签写作 `old - displacement`。[算法 1](https://arxiv.org/html/2610.12572v1#S4.SS3) · [作者的速度回归实现](https://github.com/vanzll/DiffusionART/blob/main/src/visual_rl/algorithms/art.py#L59-L94)

### 4. 两次顺序更新怎样替代 EMA 回拉？

记 $d(s_t)=v_\theta(s_t)-v^{(0)}(s_t)$。固定当前步的权重 $w$，上面的损失对单个状态的速度输出给出负梯度 $\tfrac{2w}{D}[G(c)-d(s_t)]$。两次更新的区别只在于，前向计算时模型已经走到了哪里：

| 优化器步 | 前向与反传 | 该状态的下降方向（略去正系数） |
| --- | --- | --- |
| 第一批 | 用采样参数 $\theta^{(0)}$ 前向，更新到 $\theta^{(1)}$ | 起点 $d=0$，方向为 $G(c)$。 |
| 第二批 | 用 $\theta^{(1)}$ 在第二批自己的状态上前向，目标仍用采样时的缓存，更新到 $\theta^{(2)}$ | 方向为 $G(c)-d$，其中 $-d$ 把已发生的偏移拉回。 |

第二批某个状态若已经走了 $0.8G$，还剩 $0.2G$ 需要学；若已走了 $1.2G$，就朝回修正 $0.2G$。回拉量由**本轮第一步在这个状态上造成的实际偏移**决定，由此省去跨轮维护 EMA、再为不同任务调 $\eta$ 的步骤。下一轮用 $\theta^{(2)}$ 采样并刷新参照。这个机制与组内共享的奖励方向配合使用：图 6(b) 中，只做一次更新的 ART 初期学得快，随后表现恶化，两次更新的版本更稳定。[论文 §4.2](https://arxiv.org/html/2610.12572v1#S4.SS2) · [图 6(b)](https://arxiv.org/html/2610.12572v1#S5.SS1)

### 5. 信赖域掩码约束哪些更新？

即使有回拉，第二步的 $G-d$ 仍可能把一个已经偏得很远的状态继续向外推。这里的判据借自 **Flow-DPPO 的非对称信赖域掩码**。Flow-DPPO 对新旧策略的单步高斯转移直接计算 KL 散度。越过阈值后，进一步偏离旧策略的更新会被屏蔽，朝旧策略回调的更新仍然保留。[Flow-DPPO 原论文](https://arxiv.org/abs/2606.11025)

ART 把这个原则用在确定性 ODE 轨迹的速度回归上。**偏了多远？** 借用 Flow-GRPO 的 ODE 到 SDE 构造，为新旧速度各配一个同方差的参考高斯转移。设 $\mu_\theta,\mu_0$ 为二者的均值，用参考转移的每坐标平均 KL，即 $m(s_t)=\|\mu_\theta-\mu_0\|^2/(2D\sigma_{\rm ref}^2)$，度量 ODE 单步的漂移。**还会不会继续向外？** 在 ART 的第二次更新中，沿 $G-d$ 移动时，$\|d\|^2/2$ 的方向导数是 $\langle d,G-d\rangle$。结合这两个量，得到该状态的损失权重。[DiffusionART §4.3，式 (7)–(8)](https://arxiv.org/html/2610.12572v1#S4.SS3)

```math
w(s_t)=
\begin{cases}
0, & m(s_t)\ge\delta\ \text{且}\ \langle d,G(c)-d\rangle>0,\\
t, & \text{其他情况}.
\end{cases}
```

论文取 $\delta=10^{-5}$。若漂移超阈值且更新还要向外走，就跳过**该状态的整个损失**；即使已经超阈值，向内修正的更新仍保留。回到上例，假设 KL 都已超阈值：$d=0.8G$ 时还想向外走 $0.2G$，应屏蔽；$d=1.2G$ 时准备向内走 $0.2G$，应保留。图 8 在相同的两步训练上移除掩码作对照，观察到无掩码版本的奖励中途出现回落。[论文 §4.3，式 (7)–(8)](https://arxiv.org/html/2610.12572v1#S4.SS3) · [视频实验图 8](https://arxiv.org/html/2610.12572v1#S5.SS2)

把两次更新和约束放进同一个循环，就能看清楚哪些量会刷新。下面沿用去噪速度的符号，假定每个 minibatch 已将选中的轨迹状态排在第 0 维，且每个状态都带着所属提示词的 $G(c)$：

```python
for batch in (first_half, second_half):
    v = model(batch.x_t, batch.t, batch.condition)
    target = (batch.v_old + batch.direction).detach()
    with torch.no_grad():
        drift = v.detach() - batch.v_old
        descent = batch.direction - drift
        outward = (drift * descent).flatten(1).sum(1) > 0
        kl = reference_kl_per_coordinate(batch, v.detach(), batch.v_old)
        weight = batch.t * ~((kl >= threshold) & outward)
    error = (v - target).square().flatten(1).mean(1)
    loss = (weight * error).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

第一批执行完最后一行，第二批才调用模型。此时当前预测、偏移和掩码都会刷新，两批共用的采样参照与组方向保持冻结；两个优化器步完成后才生成下一批轨迹。[论文算法 1](https://arxiv.org/html/2610.12572v1#S4.SS3)
