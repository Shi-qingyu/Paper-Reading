# Paper Reading

## 扩散模型 / 在线强化学习

### DiffusionNFT

奖励模型只给最终生成结果打分。DiffusionNFT 如何用这个标量，教模型调整每个带噪状态上的速度预测？这篇笔记从同一提示词下的候选评分出发，推导到训练时实际使用的双分支损失。[论文（ICLR 2026）](https://arxiv.org/abs/2509.16117v2) · [项目主页](https://research.nvidia.com/labs/cosmos-lab/diffusionnft/)

| 步骤 | 阅读笔记 | 核心问题 |
| --- | --- | --- |
| 1–7 | [从终点奖励到速度场更新](notes/online-rl/algorithm/DiffusionNFT/README.md) | 怎样从组内奖励定义正、负分布，推导速度更新方向，再构造单样本回归监督？ |

### Flow-GRPO

提示词要求画四个杯子，奖励函数只给最终图像打分。Flow-GRPO 怎样用这个分数，改变每一步去噪的概率？笔记先解释 ODE 遇到的密度比问题，再构造 SDE，从单步高斯推导完整的 GRPO loss，最后用伪代码走完一轮采样、评分和更新。[论文网页版（NeurIPS 2025，v5）](https://arxiv.org/html/2505.05470v5) · [作者代码](https://github.com/yifan123/flow_grpo)

| 步骤 | 阅读笔记 | 核心问题 |
| --- | --- | --- |
| 1–4 | [从终点奖励到策略更新](notes/online-rl/algorithm/FlowGRPO/README.md) | 为什么要从 ODE 换成 SDE？怎样从单步高斯写出 GRPO 损失，并在训练时逐步计算梯度？ |
