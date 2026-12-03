# Per-scene 文本查询

## 问题

Per-scene 模式使用每个 Gaussian 的低维 instance feature 和训练得到的
slot，通过 Attention 重建语言特征，再与文本特征计算余弦相似度。
如果将全部重建结果保存为 `(N, D)` 的 float32 矩阵，当 Gaussian 数量
`N` 很大、语言特征维度 `D` 为 SigLIP 的 1152 时，会占用大量内存。

现在的实现缓存 Gaussian 到 slot 的 Attention 权重，而不是完整的
per-Gaussian 语言特征，并在查询时利用矩阵乘法的结合律计算相似度。
Feed-forward 模式仍使用已有的 per-Gaussian 语言特征。

## 符号和原计算

| 符号 | 形状 | 含义 |
| --- | --- | --- |
| `N` | 标量 | Gaussian 数量 |
| `M` | 标量 | slot 数量 |
| `H` | 标量 | Attention 隐藏维度 |
| `D` | 标量 | 语言特征维度 |
| `Q` | `N × H` | instance feature 经归一化和投影得到的 query |
| `K` | `M × H` | slot 经归一化和投影得到的 key |
| `V` | `M × D` | 按行归一化的 slot，作为 value |
| `A` | `N × M` | Gaussian 到 slot 的 Attention 权重 |
| `L` | `N × D` | 重建的 Gaussian 语言特征 |

Attention 中沿 slot 维度计算 softmax：

```text
A = softmax(Q @ K.T / sqrt(H))
L = A @ V
```

原查询将 `L` 和文本向量分别归一化，再计算余弦相似度。以第 `i` 个
Gaussian 的权重行 `a_i`、文本向量 `t` 为例：

```text
similarity_i = (a_i @ V @ t.T) / (||a_i @ V|| * ||t||)
```

Attention 的 `Q`、`K` 和 `A` 计算位于
[`Attention.attention_weights`](../../model/model.py)，原来的重建路径仍在
同一文件的 `cross_attn` 中。

## 重排相似度计算

矩阵乘法满足结合律，因此：

```text
(A @ V) @ t.T = A @ (V @ t.T)
```

先计算每个 slot 与文本的点积 `V @ t.T`，然后用 `A` 对这些点积加权，
即可得到与先重建 `L` 再计算点积相同的数学结果。

这里是**结合律，不是交换律**：矩阵顺序没有改变，只改变了括号的位置。
softmax 仍须先在 `Q @ K.T / sqrt(H)` 上沿 slot 维度计算，不能随意移出。

一次查询包括一个正提示词和四个负提示词。设归一化后的文本矩阵为
`E`，形状是 `5 × D`：

```text
slot_similarities = V @ E.T               # M × 5
unnormalized_similarity = A @ slot_similarities  # N × 5
```

实际实现对 `A` 分批计算，因此不会一次生成所有批次的中间结果。正、
负提示词都使用同一个计算路径。

## 保留余弦归一化

仅重排点积还不够：原实现对重建后的语言特征也进行了归一化。如果省略
`||a_i @ V||`，得到的将不是原来的余弦相似度。

对 `V.T` 做 QR 分解：

```text
V.T = U @ R
```

其中 `U` 的列正交。因为正交变换保持向量长度：

```text
a_i @ V = a_i @ R.T @ U.T
||a_i @ V|| = ||a_i @ R.T||
```

所以可以在 slot 派生空间中计算范数，而无需通常情况下重建 `D` 维语言
向量：

```text
normalized_text = normalize(text)
numerator = a_i @ (V @ normalized_text.T)
denominator = ||a_i @ R.T||
similarity = numerator / max(denominator, 1e-12)
```

浮点计算中，如果重建向量接近零，QR 分解的误差可能被归一化放大。
代码对计算出的范数小于 `1e-5` 的行回退到原来的高维计算；回退在当前
批次内进行，不缓存完整的 `(N, D)` 矩阵。数学重排等价，但由于浮点运算
顺序不同，结果不保证逐位一致。

## 实际执行流程

### 启动时

1. 加载 Gaussian、可选的 MLP 和 Attention 模型。
2. 每批最多取 8192 个 Gaussian，获取 instance feature；若启用了 RGB
   或几何输入，也按原顺序拼接到输入中。
3. 计算并缓存 `A`，形状为 `(N, M)`，保存于 CPU 内存。
4. 对 slot 按行归一化得到 `V`，计算并保存 QR 分解中的 `R`。
5. 编码负提示词，检查文本与 slot 的维度是否匹配，并生成 PCA 颜色。

Attention 权重在启动时计算并缓存，后续每次文本查询不重新计算。

对应实现：

- 分批组织模型输入：
  [`instance_feature_batches`](../../utils/semantic_features.py)。
- 缓存 Attention 权重、slot 和 QR 结果：
  [`load_models`](./app.py)。

### 查询时

1. 对用户输入进行文本编码。
2. 将正提示词与缓存的负提示词分别归一化，组成文本矩阵 `E`。
3. 计算 `V @ E.T`。
4. 每次读取最多 32768 行缓存的 Attention 权重，计算相似度和范数。
5. 对每个 Gaussian，分别计算正提示词与四个负提示词的二分类 softmax
   概率，取正类概率的最小值作为查询分数。
6. 按界面阈值筛选有效 Gaussian，并更新显示。

固定负提示词为 `object`、`things`、`stuff`、`texture`。评分和界面入口
分别位于 [`score_slot_query`](./app.py) 和 `InteractiveFeatureViewer.run_query`。
Feed-forward 的原评分路径为同文件中的 `score_query`。

## Language features 视图

如果 PCA 视图仍然先生成完整的 `L = A @ V`，启动时仍需要大量内存。
现在该视图对 `A @ R.T` 做 PCA：因为 `A @ V = A @ R.T @ U.T`，
两种表示只相差正交变换，理论上具有相同的距离和 PCA 结构。

[`build_feature_colors`](./app.py) 最多取 10 万个有效 Gaussian 拟合 PCA，
然后分批生成颜色。PCA 主成分的符号不唯一，因此颜色可能翻转；浮点
运算也可能带来细微差异。

## 内存估算和限制

假设 `N = 100 万`、`D = 1152`、`M = 128`，使用 float32：

| 主要缓存 | 形状 | 大小 |
| --- | --- | --- |
| 原语言特征 `L` | `100 万 × 1152` | 约 4.29 GiB |
| 现 Attention 权重 `A` | `100 万 × 128` | 约 0.48 GiB |

这仅比较主要矩阵，不包括 Gaussian、模型、PCA 样本、查询批次及其他
临时内存。收益取决于 slot 数量：如果 `M` 接近或超过 `D`，缓存的内存
优势会缩小或消失。QR 范数计算也有额外开销，不能保证查询速度一定更快。

浮点误差可能使极接近阈值的 Gaussian 在两种计算下得到不同的筛选结果。
相关测试覆盖 512/1152 维评分、跨批次、零向量和相互抵消、PCA 及 CUDA
上的 per-scene 流程，见 [`test_feed_forward.py`](../../tests/test_feed_forward.py)
和 [`test_semantic_pipeline.py`](../../tests/test_semantic_pipeline.py)。
