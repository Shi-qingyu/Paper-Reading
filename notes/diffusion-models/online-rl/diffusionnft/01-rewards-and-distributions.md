# DiffusionNFT · 奖励与样本分布

DiffusionNFT 要解决的问题是：**奖励模型只给最终生成结果一个分数 $R$，我们怎样用这个标量，教扩散模型在某个带噪状态 $s=(x_t,t,c)$ 上改变它预测的速度向量？**

它的思路是先回答**速度应该往哪里改**，再回答**训练时用什么监督**。前者通过比较高分和低分样本的速度场，得到理论方向 $\Delta(s)$；后者把这个方向写成一个条件期望，于是每条样本都能提供一个可计算的回归标签。[Cosmos Lab](https://research.nvidia.com/labs/cosmos-lab/diffusionnft/)

## 第一步　生成候选，把原始奖励转成相对优势

**目标**　确定同一个 prompt 下，旧模型生成的哪些结果相对更好，哪些相对更差。

**思路**　用旧模型生成一组候选。每个候选与组内平均水平的分差，决定它提供正反馈还是负反馈。

**具体实现**　将当前模型 $v_\theta$ 和旧模型 $v_{\mathrm{old}}$ 初始化为同一个预训练模型。给定 prompt $c$，用 $v_{\mathrm{old}}$ 从不同初始噪声生成 $K$ 个干净终点 $x_0^{(1)},\ldots,x_0^{(K)}$。奖励模型分别给出原始分数 $R_i$，然后计算

```math
\bar R=\frac1K\sum_{i=1}^K R_i,\qquad
A_i=\operatorname{clip}\!\left(\frac{R_i-\bar R}{Z_c},-1,1\right),\qquad
r_i=\frac{1+A_i}{2}.
```

后面始终使用这三个符号：

| 符号 | 含义 | 用途 |
|---|---|---|
| $R_i$ | 原始奖励 | 衡量生成结果的表现 |
| $A_i\in[-1,1]$ | 带符号的相对优势 | 决定样本速度残差以什么符号、多大权重进入监督 |
| $r_i\in[0,1]$ | 正分支权重 | 正分支用 $r_i$，负分支用 $1-r_i$ |

$Z_c>0$ 是缩放因子，论文给出的一种选择是全局奖励标准差。一个样本恰好达到组均值时，$A_i=0,\ r_i=0.5$。这一轮训练只需保存 $(c,x_0^{(i)},r_i)$，后面会对终点重新加噪。[论文 PDF](https://openreview.net/pdf/691a46df56cb17e89683ecf8cadc325bb8c7006b.pdf)

## 第二步　用 $r$ 和 $1-r$ 定义正、负样本分布

**目标**　先在干净样本空间里说明，什么叫“比旧模型更好的分布”。

**思路**　对旧模型生成的同一批样本做两种加权。按 $r$ 加权，高分样本占比增加，得到正分布 $p_+$。按 $1-r$ 加权，低分样本占比增加，得到负分布 $p_-$。

**具体推导**　固定 prompt $c$，记旧分布下的平均正权重为 $\mu=\mathbb E_{\mathrm{old}}[r\mid c]$。在总体分布的写法下，

```math
p_+(x_0\mid c)=\frac{r(x_0,c)}{\mu}\,p_{\mathrm{old}}(x_0\mid c),
\qquad
p_-(x_0\mid c)=\frac{1-r(x_0,c)}{1-\mu}\,p_{\mathrm{old}}(x_0\mid c).
```

为什么值得朝 $p_+$ 学？直接算它的平均奖励：

```math
\mathbb E_{p_+}[r\mid c]
=\frac{\mathbb E_{\mathrm{old}}[r^2\mid c]}{\mu}
=\mu+\frac{\operatorname{Var}_{\mathrm{old}}(r\mid c)}{\mu}.
```

只要同一 prompt 下的 $r$ 有变化，正分布的平均 $r$ 就高于旧分布。**这给了我们第一个明确目标：提高模型生成高分样本的概率。** 实现时保留软权重即可，每条样本可以同时对两个分支作贡献。[论文 PDF](https://openreview.net/pdf/691a46df56cb17e89683ecf8cadc325bb8c7006b.pdf)

---

[论文索引](../../../../README.md) ｜ [下一篇 · 速度场与优化方向](02-velocity-fields.md)
