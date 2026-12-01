# DiffusionART · 从终点奖励到速度更新

**同一段视频做了几次编辑，评分器能告诉我们哪次改得更好。怎样把这个分数，变成某个去噪时刻上速度网络可以学习的向量？** DiffusionART 的做法是先在终点上求方向，再沿实际走过的 ODE 轨迹训练。下文用“删掉路边的车，保留行人和街景”作为例子。原论文在图像和视频生成上做了实验，H3Remover 随后把这个方法用于 MiniMax H3 视频编辑。[DiffusionART 论文网页版](https://arxiv.org/html/2610.12572v1) · [作者项目页](https://vanzll.github.io/diffusionart-project/)

DiffusionART 从 DiffusionNFT 的一个问题出发。给生成终点重新加噪后，拟合这些样本的理想速度可能与旧模型生成终点时实际使用的速度有差距。NFT 的更新会同时响应奖励和这份速度差。ART 直接以沿途的真实旧预测为基准，把整组估出的奖励方向加上去，所以能单独写出奖励带来的速度改变量。[论文对 DiffusionNFT 的分析](https://arxiv.org/html/2610.12572v1#S3.SS1)

## 第一步　用当前模型生成一组候选，保存终点和沿途速度

**目标**　记录每个候选的终点评分，以及生成它时各个带噪状态上的速度预测。

**思路**　固定条件 $c$。文生视频中它是提示词，视频编辑中它还包括原片和编辑指令。给同一条件换不同的初始噪声，即使用确定性 ODE 采样，也能得到不同的候选。

**怎么做**　用本轮开始时的模型生成 $K$ 条轨迹。第 $i$ 条的终点 latent 记作 $x_0^{(i)}$，解码后交给评分器，得到标量 $R_i$。把终点 latent 和分数配对保存。对于准备训练的去噪步，还要保存状态 $s_t=(x_t,t,c)$ 和采样时网络给出的速度 $v_{\mathrm{old}}(s_t)$。**old 就是本轮采样时的当前模型。** 把它的预测缓存下来，两次更新期间就有一个固定的参照。下一轮再用更新后的模型生成新候选。[论文算法 1](https://arxiv.org/html/2610.12572v1#S4.SS3)

**速度的符号约定。** 下文沿用 ART 论文， $t=1$ 是纯噪声， $t=0$ 是干净终点。以 Euler 步为例，令 $h=t-t_{\mathrm{next}}>0$，则 $x_{t_{\mathrm{next}}}=x_t+h\,v(s_t)$。因此这里的正速度指向去噪方向，对应线性插值的标签 $x_0-\epsilon$。若代码中的网络预测沿加噪方向的 $\epsilon-x_0$，后面回归目标的符号也要同步换向。[论文附录 C.2](https://arxiv.org/html/2610.12572v1#A3.SS2)

## 第二步　从每个候选的标量奖励，算出全组共享的方向

**目标**　找出终点 latent 往哪个方向变化时，组内奖励倾向于升高。

**思路**　设想在旧模型的终点分布里，轻微提高高分样本的权重。加权后，平均终点往哪里移动？固定 $c$，把每个终点的权重乘以 $e^{\tau R}$。当 $\tau=0$ 时，所有样本保持原权重。将加权均值对权重参数求导，就得到最初的移动方向。

```math
\begin{aligned}
\mathbb E_{p_\tau}[x_0\mid c]
&=\frac{\mathbb E_{\mathrm{old}}[x_0 e^{\tau R}\mid c]}
        {\mathbb E_{\mathrm{old}}[e^{\tau R}\mid c]},\\
\left.\frac{\mathrm d}{\mathrm d\tau}\mathbb E_{p_\tau}[x_0\mid c]\right|_{\tau=0}
&=\mathbb E_{\mathrm{old}}[x_0 R\mid c]
  -\mathbb E_{\mathrm{old}}[x_0\mid c]\,\mathbb E_{\mathrm{old}}[R\mid c].
\end{aligned}
```

右边就是奖励与终点 latent 的协方差。奖励是标量，latent 有 $D$ 个坐标，所以这个协方差本身是一个与 latent 同形状的**向量**。它为何能和速度联系起来？在线性 flow matching 中，给终点重新加一份独立噪声 $\epsilon$，去噪速度标签是 $u=x_0-\epsilon$。这份新噪声与终点奖励独立，因此固定 $c$ 时有 $\mathrm{Cov}(R,u\mid c)=\mathrm{Cov}(R,x_0\mid c)$。这个等式解释了**组平均**的速度方向。把它共享给同一条件的各个中间状态，是 ART 的训练设计。[论文第 4.1 节与引理 2](https://arxiv.org/html/2610.12572v1#S4.SS1)

**怎么做**　用第一步得到的 $K$ 对终点和奖励估计协方差。用 $\bar R$ 和 $\bar x_0$ 分别表示奖励和终点的组内均值。

```math
\begin{aligned}
C(c)&=\frac{1}{K}\sum_{i=1}^K (R_i-\bar R)(x_0^{(i)}-\bar x_0),\\
G(c)&=\frac{C(c)}{\mathrm{RMS}(C(c))},
\qquad \mathrm{RMS}(C)=\sqrt{\frac{1}{D}\sum_{j=1}^{D} C_j^2}.
\end{aligned}
```

先在候选之间求和，再沿 latent 坐标计算 RMS。这样把所有奖励从百分制换成十分制， $G(c)$ 的方向和大小都不变。若 $C(c)=0$，取 $G(c)=0$，本组这一轮没有奖励指引。[论文式 (5)](https://arxiv.org/html/2610.12572v1#S4.SS1)

**只比较两个编辑结果也能算。** 假设 A 删车后保住了行人，B 连行人也抹掉了。将 A、B 的偏好标签分别记成 1、0。代入上式， $C(c)=(x_0^A-x_0^B)/4$。归一化后，方向就是从 B 的终点指向 A 的终点。平局给两个候选各 0.5，方向为零。这个差向量也包含两次采样间偶然的差异，因此一次胜负给出的是一组样本的估计。[论文第 4.4 节与成对偏好推导](https://arxiv.org/html/2610.12572v1#A3.SS3)

## 第三步　把方向加到沿途的旧速度上，两次更新共用同一目标

**目标**　给每个已采状态一个可以直接回归的标签，并控制当前速度偏离旧速度的幅度。

**思路**　同一条件下，所有候选、所有选中的时刻都共享 $G(c)$。每个状态还有自己的旧速度。对某条轨迹中的某一步，回归标签和损失分别为

```math
v_{\mathrm{tgt}}(s_t)=v_{\mathrm{old}}(s_t)+G(c),
\qquad
L(s_t)=\frac{w(s_t)}{D}
       \bigl\|v_\theta(s_t)-v_{\mathrm{tgt}}(s_t)\bigr\|^2 .
```

所以低分候选经过的状态也会向同一个组方向学习。高低分的符号已经体现在第二步的协方差里，到这一步无需再乘一次单样本优势。上式使用去噪速度。作者代码回归沿加噪方向的原始网络输出时，对应的标签写成 `old - displacement`。[论文第 4.1–4.2 节](https://arxiv.org/html/2610.12572v1#S4.SS1) · [作者的速度回归实现](https://github.com/vanzll/DiffusionART/blob/main/src/visual_rl/algorithms/art.py#L59-L94)

**怎么做**　先用完整候选组算好 $G(c)$，再把本轮轨迹均分为两个互不重叠的小批次。第一批走一次优化器，第二批用新权重再走一次优化器。两批都用采样时冻结的旧预测。令 $d(s_t)=v_\theta(s_t)-v_{\mathrm{old}}(s_t)$，对当前速度取负梯度可得

```math
-\nabla_{v_\theta} L(s_t)=\frac{2w(s_t)}{D}\bigl[G(c)-d(s_t)\bigr].
```

- **第一次更新**前，当前参数就是采样参数， $d=0$。使损失下降的速度改变量指向 $G(c)$。
- **第二次更新**前，第一批已经改变了共享网络的参数，第二批的预测也可能发生漂移。此时方向为 $G(c)-d$。举例说，在 $G$ 方向上已走了目标位移的八成，这一方向只剩两成需要拟合。若每次更新都用最新预测重建标签，这个回拉项就会消失。[论文式 (6)](https://arxiv.org/html/2610.12572v1#S4.SS2)

**哪些状态还要屏蔽？** 默认权重 $w=t$，越接近纯噪声端，权重越大。作者又用同一状态下当前速度与旧速度各自诱导的**参考高斯**衡量漂移。设两个参考单步均值为 $\mu_\theta,\mu_{\mathrm{old}}$，共同协方差为 $\sigma_{\mathrm{ref}}^2 I$，每坐标平均 KL 为

```math
m(s_t)=\frac{\|\mu_\theta-\mu_{\mathrm{old}}\|^2}{2D\sigma_{\mathrm{ref}}^2}.
```

当 $m\geq\delta$ **并且** $\langle d,G-d\rangle>0$ 时，将该状态的 $w$ 设为零。前一项说明已偏离较远，后一项说明再更新会向外走得更远。朝回走的更新仍保留。论文取 $\delta=10^{-5}$，每次更新前重算权重，反传时将它视为常量。真实轨迹始终由 ODE 产生，参考高斯只用来计算这个距离。[论文式 (7)–(8)](https://arxiv.org/html/2610.12572v1#S4.SS3) · [参考高斯的参数](https://arxiv.org/html/2610.12572v1#A3.SS2)

## 第四步　对照伪代码看一轮训练

下面的 `denoising_velocity` 按论文的去噪方向返回速度。每条轨迹保存干净终点，以及被选为训练时刻的状态、下一时刻和旧速度。终点用于算组方向，回放时重新送进网络的是已采过的 $x_t$。

```python
for conditions in condition_batches:
    batch = []
    with no_grad():
        for c in conditions:
            # 同一条件、独立初始噪声。采到终点，缓存选中时刻的旧预测。
            paths = [ode_rollout(model, c, cache_steps=train_steps) for _ in range(K)]
            x0 = stack([p.endpoint_latent for p in paths])
            R = tensor([reward(c, decode(x)) for x in x0])
            # 奖励沿候选维中心化，每个标量乘一个同组的中心化 latent。
            centered_R = R - R.mean()
            centered_x = x0 - x0.mean(dim=0)
            cov = stack([r * x for r, x in zip(centered_R, centered_x)]).mean(dim=0)
            scale = rms(cov)
            G = cov / scale if scale > 0 else zeros_like(cov)
            batch.extend((path, G) for path in paths)

    for half in split_into_two_disjoint_halves(batch):
        optimizer.zero_grad()
        n = sum(len(path.cached_steps) for path, G in half)
        for path, G in half:
            for s, t_next, v_old in path.cached_steps:
                v = denoising_velocity(model, s)       # 当前参数在旧状态上重新前向
                target = v_old + G                    # 两项均来自本轮冻结的缓存
                with no_grad():
                    d = v - v_old
                    m = reference_gaussian_kl_per_coord(s, t_next, v, v_old)
                    outward = dot_flat(d, G - d) > 0
                    w = 0.0 if m >= delta and outward else s.t
                (w * mse_over_coordinates(v, target) / n).backward()
        optimizer.step()                              # 每个半批一次，共两次
```

**每条视频要算几次 loss？** 设每条轨迹有 $T$ 次去噪前向，选其中 $M$ 个时刻训练。按一次遍历计，每条轨迹先做 $T$ 个无梯度采样步，再贡献 $M$ 个状态的回归损失。两次优化器更新分别消费不同的轨迹，每条轨迹只属于一批。若每批把多个状态一起送入网络，前向调用次数会改变，参与训练的状态数仍是每条 $M$ 个。[论文算法 1](https://arxiv.org/html/2610.12572v1#S4.SS3)

## 在 MiniMax H3 上怎样用于视频编辑？

H3Remover 在 **MiniMax H3 Base Ref2VA** 上做物体删除。此时 $c$ 具体是**原视频、把目标遮罩高亮的视频、删除指令**。对同一个 $c$ 生成 4 个编辑候选，编辑后的干净视频 latent 就是 $x_0^{(i)}$。训练只需要源片和目标标注，评分时无需一条已经把物体删干净的标准答案。[H3Remover 方法](https://arxiv.org/html/2611.24633#S3)

**以删车为例， $R_i$ 奖励什么？** 目标区的深度变化用来判断车后方的景物是否露出。背景的相对深度顺序用来检查街景几何是否保住。保护区域内的 RGB 变化用来检查是否误改了行人等无关内容，阴影和反射区域允许随车一起改变。最后用 HPSv3 补充感知质量评分。所有候选共用从源片确定的评分区域，所以几个分数可以在相同条件下比较。这个奖励没有显式的时序项，时序连贯性依赖基座先验和逐帧约束。[奖励设计与局限](https://arxiv.org/html/2611.24633#S3.SS5)

**一轮采样和更新要算多少步？** H3Remover 的公开配置每轮用 8 条源片，每条生成 4 个候选，共 32 条轨迹。每条轨迹的时间网格有 **10 个点，对应 9 次去噪前向**。训练从中选 **4 个时刻**回放，只在生成的视频 token 上计算 loss。32 条轨迹分为两个各含 16 条的半批，先后更新 rank-16 LoRA。因此每轮共训练 $32\times4=128$ 个轨迹状态，优化器走 2 步。这个数字来自物体删除的 Ref2VA 配置。[H3Remover 训练配置](https://github.com/chenkangjie1123/H3Remover/blob/main/docs/training.md#full-recipe) · [回放与更新代码](https://github.com/chenkangjie1123/H3Remover/blob/main/pipeline/training/__main__.py)

## 和前两篇笔记对照

| 方法 | 终点反馈怎么进入更新 | 网络在哪些状态上训练 |
| --- | --- | --- |
| [Flow-GRPO](../FlowGRPO/README.md) | 每条轨迹的组内优势乘到已采动作的新旧密度比上 | SDE 去噪轨迹中选中的实际转移 |
| [DiffusionNFT](../DiffusionNFT/README.md) | 相对奖励决定同一终点在正、负速度回归分支中的权重 | 对干净终点重新加噪构造的状态 |
| DiffusionART | 一组终点与奖励先聚成向量 $G(c)$，再用旧速度加这个方向作为冻结标签 | ODE 去噪轨迹中选中的实际状态 |

原论文的 HunyuanVideo-13B 成对偏好实验给出了组大小与成本的对照。训练同样 400 次更新， $K=2$ 用 260.8 GPU 小时，评估视觉质量分为 12.235。用 $K=8$ 时耗费 883.3 GPU 小时，得分为 12.092。这说明在这组文生视频实验中，一对胜负样本已经能给出有用的方向。[DiffusionART 论文表 1](https://arxiv.org/html/2610.12572v1#S5.SS2)
