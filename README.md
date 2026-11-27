# Paper Reading

## 扩散模型 / 在线强化学习

### DiffusionNFT

奖励模型只给最终生成结果打分。DiffusionNFT 如何用这个标量，教模型调整每个带噪状态上的速度预测？这篇笔记从同一提示词下的候选评分出发，推导到训练时实际使用的双分支损失。[论文（ICLR 2026）](https://arxiv.org/abs/2509.16117v2) · [项目主页](https://research.nvidia.com/labs/cosmos-lab/diffusionnft/)

| 步骤 | 阅读笔记 | 核心问题 |
| --- | --- | --- |
| 1–2 | [奖励与样本分布](notes/diffusion-models/online-rl/diffusionnft/01-rewards-and-distributions.md) | 怎样把组内评分转成相对优势，再用软权重定义正、负分布？ |
| 3–5 | [速度场与优化方向](notes/diffusion-models/online-rl/diffusionnft/02-velocity-fields.md) | 在什么假设下，靠近正分支和远离负分支会给出相同的速度更新方向？ |
| 6–7 | [训练监督与模型更新](notes/diffusion-models/online-rl/diffusionnft/03-training-objective.md) | 怎样用单样本速度残差构造监督，并用更新后的旧模型采集下一轮数据？ |
