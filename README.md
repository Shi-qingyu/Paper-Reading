# Paper Reading

## 扩散模型 / 在线强化学习

### DiffusionNFT

奖励模型只给最终生成结果打分。DiffusionNFT 如何用这个标量，教模型调整每个带噪状态上的速度预测？这篇笔记从同一提示词下的候选评分出发，推导到训练时实际使用的双分支损失。[论文（ICLR 2026）](https://arxiv.org/abs/2509.16117v2) · [项目主页](https://research.nvidia.com/labs/cosmos-lab/diffusionnft/)

| 步骤 | 阅读笔记 | 核心问题 |
| --- | --- | --- |
| 1–2 | [奖励与样本分布](notes/diffusion-models/online-rl/diffusionnft/01-rewards-and-distributions.md) | 怎样把组内评分转成相对优势，再用软权重定义正、负分布？ |
| 3–5 | [速度场与优化方向](notes/diffusion-models/online-rl/diffusionnft/02-velocity-fields.md) | 在什么假设下，靠近正分支和远离负分支会给出相同的速度更新方向？ |
| 6–7 | [训练监督与模型更新](notes/diffusion-models/online-rl/diffusionnft/03-training-objective.md) | 怎样用单样本速度残差构造监督，并用更新后的旧模型采集下一轮数据？ |

### Flow-GRPO

提示词要求画四个杯子，奖励函数只给最终图像打分。Flow-GRPO 怎样用这个分数，改变每一步去噪的概率？笔记先解释 ODE 遇到的密度比问题，再构造 SDE，从单步高斯推导完整的 GRPO loss，最后用伪代码走完一轮采样、评分和更新。[论文网页版（NeurIPS 2025，v5）](https://arxiv.org/html/2505.05470v5) · [作者代码](https://github.com/yifan123/flow_grpo)

| 步骤 | 阅读笔记 | 核心问题 |
| --- | --- | --- |
| 1–3 | [去噪轨迹与 GRPO 损失](notes/diffusion-models/online-rl/FlowGRPO/01-trajectories-and-rewards.md) | 为什么要从 ODE 换成 SDE？怎样用终点优势、单步密度比和参考策略的 KL 算出 GRPO 损失？ |
| 4 | [策略更新与少步采样](notes/diffusion-models/online-rl/FlowGRPO/03-policy-update-and-sampling.md) | 按伪代码走一轮训练，哪些量在采样时缓存，哪些量在更新时重算并求导？ |
