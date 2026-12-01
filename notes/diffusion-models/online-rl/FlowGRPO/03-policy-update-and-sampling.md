# Flow-GRPO · 策略更新与少步采样

## 第四步　按伪代码完成一轮在线训练

**目标**　把第三步得到的 loss 落到一次参数更新上。沿着同一个已采动作，看清旧对数密度何时保存、当前对数密度何时重算、梯度何时进入速度网络。

**思路**　先关闭梯度，生成轨迹、保存转移并给终图打分。再固定这批轨迹，用当前策略给已采动作打分，逐步反传。采样时使用的模型就是本轮 old，冻结的预训练模型 ref 只用于 KL。

**怎么做**　下面的伪代码按论文的组内优势、联合高斯对数密度和闭式 KL 计算。每个提示词生成 $G$ 条轨迹，每条采满 $T$ 步，然后取生成顺序中的前 $M$ 步训练。设 $M=T$ 就遍历论文式 (5) 的所有时间步。`sum_latent` 只对单个潜变量的坐标求和，保留批次维。[论文式 (4)–(5)](https://arxiv.org/html/2505.05470v5#S4.E4)

```python
model = pretrained_model_with_trainable_lora()
optimizer = AdamW(model.trainable_parameters(), lr=lr)
ref = frozen_base_without_adapter(model)          # 共享冻结基座，关闭 LoRA
grid = denoising_time_pairs(T)                    # T 对 (t, t_next)，从 1 走到 0

def step_gaussian(net, state, t_next):
    c, t, x = state
    dt = t_next - t                               # 去噪时 dt < 0
    sigma = noise_schedule(t)                     # 与采样时使用同一噪声日程
    v = net(x, t, c)                              # 一次前向得到速度
    drift = v + sigma**2 / (2*t) * (x + (1-t)*v)
    return x + dt*drift, sigma**2 * abs(dt)        # 均值 mu，每个坐标的方差 q

def logp(y, mu, q):
    return -0.5 * sum_latent((y-mu)**2 / q + log(2*pi*q))

for prompts in prompt_batches:
    buffer = []
    with no_grad():                               # 采样期间 model 的参数固定
        for c in prompts:
            paths, scores = [], []
            for i in range(G):
                x, path = sample_initial_noise(), []
                for t, t_next in grid:
                    s = (c, t, x)
                    mu_old, q = step_gaussian(model, s, t_next)
                    y = mu_old + sqrt(q) * randn_like(x)
                    path.append((s, y, logp(y, mu_old, q)))
                    x = y                         # 把已采动作传给下一步
                paths.append(path)
                scores.append(reward(decode(x), c))

            R = tensor(scores)
            sd = population_std(R)
            A = (R - mean(R)) / sd if sd > 0 else zeros_like(R)
            buffer.extend(zip(paths, A))          # 每条轨迹配一个终点优势

    for paths, A in shuffled_batches(buffer):     # A 的每一项对应一条轨迹
        optimizer.zero_grad()
        for j in range(M):
            t_next = grid[j][1]
            s, y, logp_old = batch_transitions([path[j] for path in paths])  # 只读缓存
            mu, q = step_gaussian(model, s, t_next)
            ratio = exp(logp(y, mu, q) - logp_old)
            gain = minimum(ratio*A, clip(ratio, 1-eps, 1+eps)*A)
            loss = -gain
            if beta > 0:
                with no_grad():
                    mu_ref, _ = step_gaussian(ref, s, t_next)
                kl = sum_latent((mu-mu_ref)**2) / (2*q)
                loss = loss + beta*kl
            (mean(loss) / M).backward()           # 本步对轨迹取平均，再跨 M 步累积
        optimizer.step()
```

每条轨迹沿同一时间网格采样，所以一个批次的第 `j` 步共享标量 `t`、`t_next` 和方差 `q`。`noise_schedule` 在 $0<t<1$ 时取 $\sigma_t=a\sqrt{t/(1-t)}$，在 $t=1$ 时按作者的实现用第二个网格时刻计算分母，保持起始步噪声有限。作者的 SD3 代码将对数密度和 KL 中的均值差平方沿潜变量坐标取平均，伪代码用论文的坐标求和约定。新旧对数密度始终使用相同的约定。[采样器与对数密度](https://github.com/yifan123/flow_grpo/blob/fc412d22e69ef6870eeea0bbff29ba19797df677/flow_grpo/diffusers_patch/sd3_sde_with_logprob.py#L36-L73) · [作者的训练循环](https://github.com/yifan123/flow_grpo/blob/fc412d22e69ef6870eeea0bbff29ba19797df677/scripts/train_sd3.py#L844-L903)

### 哪些去噪步计算梯度？

**第一步会用到轨迹起点的纯噪声吗？** 会。更新到 `j=0` 时，取出 rollout 保存的初始纯噪声 $x_1$ 和第一步结束时的潜变量 $y$。当前模型以 $x_1,t=1,c$ 为输入算出高斯均值，再计算 $\log\pi_\theta(y\mid x_1,t=1,c)$，与缓存的旧对数密度相减就得到 log ratio。初始噪声自身的先验密度 $p(x_1)$ 与模型参数无关，单步 ratio 里没有这一项。至于采样第一步时额外抽的高斯噪声，它的作用已经体现在 $y$ 里，更新时直接复用这个 $y$。[轨迹如何保存起点和下一点](https://github.com/yifan123/flow_grpo/blob/fc412d22e69ef6870eeea0bbff29ba19797df677/flow_grpo/diffusers_patch/sd3_pipeline_with_logprob.py#L278-L336) · [更新时如何计算条件密度](https://github.com/yifan123/flow_grpo/blob/fc412d22e69ef6870eeea0bbff29ba19797df677/scripts/train_sd3.py#L175-L207)

`batch_transitions` 只读缓存的状态、动作和旧对数密度。下一行 `step_gaussian(model, s, t_next)` 才重新做前向，用原来采到的 `y` 计算新密度。即使初次更新前 `ratio` 恰为 1，当前均值仍对模型参数有梯度。整个训练循环复用同一批终图和奖励，下一轮 rollout 才重新生成轨迹。伪代码把一次更新的轨迹放进一个批次，作者用 Accelerate 在去噪步和小批次之间累积梯度。[采样与缓存](https://github.com/yifan123/flow_grpo/blob/fc412d22e69ef6870eeea0bbff29ba19797df677/scripts/train_sd3.py#L618-L662) · [逐步反传](https://github.com/yifan123/flow_grpo/blob/fc412d22e69ef6870eeea0bbff29ba19797df677/scripts/train_sd3.py#L844-L903)

**作者公开的 SD3.5-M GenEval 配置**采样 $T=10$ 步，设置 `timestep_fraction = 0.99`。训练脚本取整得到 $M=\lfloor 10\times0.99\rfloor=9$，打乱轨迹的批次顺序，再对每条轨迹按生成顺序遍历前 9 次转移。第 10 步仍要生成终图来获得奖励。这个配置每条轨迹贡献 9 个单步损失，各步累积梯度后才更新权重。[GenEval 配置](https://github.com/yifan123/flow_grpo/blob/fc412d22e69ef6870eeea0bbff29ba19797df677/config/dgx.py#L74-L96) · [时间步顺序](https://github.com/yifan123/flow_grpo/blob/fc412d22e69ef6870eeea0bbff29ba19797df677/scripts/train_sd3.py#L795-L813) · [梯度累积](https://github.com/yifan123/flow_grpo/blob/fc412d22e69ef6870eeea0bbff29ba19797df677/scripts/train_sd3.py#L343-L359)

### 和常规 flow matching 相比，一张图要算几次梯度？

按一张终图、一次训练遍历来数。常规 flow matching 从训练集取一张图，随机抽一个时刻 $t$ 和一份噪声，直接构造 $x_t$，对速度网络做一次前向和一次反向。Flow-GRPO 的一张终图对应一条轨迹，参与训练的 $M$ 个时刻各有一个 $x_t$，当前速度网络在每个时刻都要重新前向并反向。主要开销来自这 $M$ 份网络计算，梯度可以累积后再做一次优化器更新。[论文式 (1)–(2)](https://arxiv.org/html/2505.05470v5#S3.E1) · [作者的逐步反向传播](https://github.com/yifan123/flow_grpo/blob/fc412d22e69ef6870eeea0bbff29ba19797df677/scripts/train_sd3.py#L844-L903)

以公开的 GenEval 配置为例，**只算当前模型的更新**，每张终图对应 9 个时间步的前向和反向，常规 FM 对应 1 个。若按论文目标用满 10 步，就是 10 比 1。**算整轮训练**时，还要计入生成轨迹的 10 个无梯度去噪步、终图评分，以及启用 KL 时参考模型在 9 个训练时间步上的无梯度前向。实际耗时取决于批处理方式和各次前向、反向的成本。[GenEval 配置](https://github.com/yifan123/flow_grpo/blob/fc412d22e69ef6870eeea0bbff29ba19797df677/config/dgx.py#L74-L96)

**这里的 batch size 按什么数？** 假设一次更新用 $B=8$ 条轨迹，每条训练 $M=10$ 步，梯度就平均了 $B\times M=80$ 个转移的损失。这 80 个转移只来自 8 张终图，同一轨迹的 10 步共享一个优势，彼此相关。按伪代码逐步反传时，每次前向处理 8 条轨迹在同一时间步的状态，反传后就能释放这一步的网络激活。10 步增加了累计计算量，显存里另外要存整条轨迹的潜变量和旧对数密度。因此，估算一次更新的计算量看 $B\times M$，估算激活显存看同时送进网络的批量。[作者的梯度累积与训练循环](https://github.com/yifan123/flow_grpo/blob/fc412d22e69ef6870eeea0bbff29ba19797df677/scripts/train_sd3.py#L844-L903)

### 少步采样、KL 与实验结果

训练图即使杯沿略糊，评分器仍可能看清它画了四个杯子还是两个。只要组内奖励能区分候选，短轨迹仍能提供学习信号。训练得到的速度网络以时间 $t$ 为输入，推理时可以在更细的时间网格上调用它。

论文的 SD3.5-M 实验用 **10 步 SDE** 从初始噪声一直走到图像终点，打分并更新策略。每个提示词取 $G=24$ 个候选。最终评估恢复为 **40 步**，附录 C.7 的出图使用 40 步 ODE。在关闭 KL 的步数消融中，从 40 步减到 10 步，三个任务达到相近最终奖励的训练加速均超过 4 倍。再减到 5 步，部分设置反而收敛得更慢。[论文第 5.3 节](https://arxiv.org/html/2505.05470v5#S5.SS3) · [附录 B.3](https://arxiv.org/html/2505.05470v5#A2.SS3) · [附录 C.7](https://arxiv.org/html/2505.05470v5#A3.SS7) · [不同步数的采样图](https://arxiv.org/html/2505.05470v5#A4.F19)

用 GenEval 奖励训练时，带 KL 和去掉 KL 都达到了 **0.95** 的测试分数。但在 DrawBench 提示词上用 DeQA 衡量画质时，预训练模型为 **4.07**，带 KL 为 **4.01**，去掉 KL 降到 **2.77**。只看“数对了几个杯子”，会漏掉图像质量的变化。在偏好对齐任务中，作者还观察到去掉 KL 后，同一提示词换多个随机种子也容易得到近似的图。[论文表 2](https://arxiv.org/html/2505.05470v5#S5.T2) · [图 6](https://arxiv.org/html/2505.05470v5#S5.F6)

论文分别用三种奖励微调同一个 SD3.5-M 基座。下表列出三次独立训练各自的测试指标，Flow-GRPO 一列取带 KL 的结果。[论文表 2](https://arxiv.org/html/2505.05470v5#S5.T2)

| 训练任务 | 怎么给终点图像打分 | 基座 | Flow-GRPO |
| --- | --- | ---: | ---: |
| 组合生成 | 用检测器与规则核对物体、数量、颜色和位置，测试看 GenEval 综合分 | 0.63 | 0.95 |
| 图中文字生成 | 用识别文字与目标文字的归一化编辑距离计算软分，部分正确也有分 | 0.59 | 0.92 |
| 人类偏好对齐 | 用从人类偏好数据训练的 PickScore 给图文对打分 | 21.72 | 23.31 |

**和 DiffusionNFT 对照着读**　两者都在同一提示词下比较候选。DiffusionNFT 保存终点与奖励，重新加噪，构造带优势权重的速度回归监督。Flow-GRPO 需要保留生成时实际经过的状态和动作。对于那张恰好画出四个杯子的高分图，它用同一个正优势，提高这条轨迹上各个已采动作的条件密度。[DiffusionNFT · 训练监督与模型更新](../diffusionnft/03-training-objective.md)

---

[上一篇 · 去噪轨迹与 GRPO 损失](01-trajectories-and-rewards.md) ｜ [论文索引](../../../../README.md)
