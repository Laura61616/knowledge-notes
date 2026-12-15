# Boruta：让特征与随机对照竞争——原理与 R 语言实践

> 知识笔记 001 · 特征选择 / 随机森林 / R 语言  
> 更新日期：2026-12-15  
> 完整代码：[001_boruta_demo.R](001_boruta_demo.R) · 运行说明：[001_README.md](001_README.md)

面对几十个甚至上千个候选变量，一个常见问题是：哪些变量对预测有用？

随机森林可以给出变量重要性，但一份排序仍然留下了一个问题：排在前面的变量，真的包含信号，还是只是随机波动中的“优胜者”？即便输入的全是噪声，也总会有一个变量排在第一。

Boruta 给这件事加入了随机对照：**先生成打乱后的影子特征，再判断原始特征能否在多轮比较中持续胜过这些对照。** 本文用一个可以复现的 R 实验解释这个过程，并保留实验中出现的一次噪声变量误选。

## 1. Boruta 想找到什么？

Boruta 属于包装式特征选择方法：它依赖底层模型给出的重要性来判断特征。经典实现使用随机森林，目标是寻找 **所有相关特征（all-relevant）**，而不是寻找一个尽可能小的预测变量集合。[原始论文](https://www.jstatsoft.org/article/view/v036i11)

这两种目标有明显区别：

| 目标 | 关心的问题 |
|---|---|
| 所有相关特征 | 哪些变量包含可以用于预测目标的信息？ |
| 精简的预测子集 | 用哪些较少的变量，就能达到需要的预测表现？ |

假设两个变量高度相关，都包含预测信息。一个精简模型可能只需要其中一个；寻找所有相关特征的方法则可能保留两个。因此，Boruta 的结果可以作为探索候选变量的起点，但不能直接当作“最优、最小”的最终模型。

“所有相关”也是方法的目标，而不是在任意样本量、任意噪声强度下都能找全真实信号的保证。

## 2. 影子特征：为每个变量制造随机对照

假设某个变量在五个样本中的值是：

```text
原始变量： 10  20  30  40  50
影子变量： 30  10  50  20  40
```

影子变量保留了原始取值及其分布，但随机打乱了样本对应关系。它用于模拟“没有原来对应关系时，仍可能产生多高的重要性”。随机打乱并不意味着在这一次有限样本中，影子变量与目标的相关性一定严格为零。

每一轮，算法把仍参与分析的原始特征与新生成的影子特征一起交给底层模型。设原始特征的重要性为 $I_j^{(t)}$，本轮所有影子特征的重要性最大值为 $M^{(t)}$，则本轮的命中记录可以写为：

$$
h_j^{(t)} = \mathbf{1}\left(I_j^{(t)} > M^{(t)}\right).
$$

也就是：特征必须超过本轮最强的随机对照，才能记一次命中。**比较基准不是影子特征的平均重要性，也不是某个固定的重要性数值。**

算法累积命中次数，使用统计检验判断待定特征是否应被确认或剔除；R 实现默认启用 Bonferroni 多重比较校正。被剔除的特征退出后续拟合，已确认的特征仍参与拟合，影子特征每轮重新打乱。全部特征都有结论，或达到迭代上限时停止。[算法源代码](https://raw.githubusercontent.com/cran/Boruta/master/R/Boruta.R)

```mermaid
flowchart TD
    A[训练集中的原始特征] --> B[生成并打乱影子特征]
    B --> C[随机森林计算重要性]
    C --> D[与本轮影子重要性最大值比较]
    D --> E[累积命中次数并进行检验]
    E --> F{仍有待定特征且未到上限？}
    F -- 是 --> B
    F -- 否 --> G[输出 Confirmed / Rejected / Tentative]
```

## 3. 如何理解三个输出状态？

| 状态 | 含义 | 后续处理 |
|---|---|---|
| `Confirmed` | 当前运行积累了足够证据，支持该特征具有预测相关性 | 作为候选特征保留，继续验证 |
| `Rejected` | 在当前数据、模型和检验设置下被判定为不相关 | 本次筛选不保留，但不作普遍无效结论 |
| `Tentative` | 达到迭代上限时仍未能确定 | 明确记录不确定性，必要时增加迭代 |

`Tentative` 不能解释为“已确认”，也不等于“毫无用处”。R 包提供 `TentativeRoughFix()`，以重要性中位数作较弱的补充判断；它会改变决策，不能把处理后的结果与原始检验结果混写。本文保留原始三分类，不自动做这一步。[Boruta 文档](https://cran.r-project.org/web/packages/Boruta/refman/Boruta.html)

## 4. R 实验：信号、相关代理与纯噪声

### 4.1 安装依赖，构造数据

首次使用时安装：

```r
install.packages(c("Boruta", "ranger"))
```

本例构造 600 个独立观测，目标变量满足：

$$
y = 3x_1 - 2x_2 + 2(x_3^2 - 1) + \varepsilon.
$$

$x_1$、$x_2$、$x_3$ 和误差项 $\varepsilon$ 都来自相互独立的标准正态分布。再加入一个与 $x_1$ 相关的代理变量，以及 10 个独立生成的噪声变量。

```r
set.seed(20261215)
n <- 600L
x1 <- rnorm(n)
x2 <- rnorm(n)
x3 <- rnorm(n)
x4_proxy <- 0.85 * x1 + sqrt(1 - 0.85^2) * rnorm(n)

noise <- as.data.frame(matrix(rnorm(n * 10L), nrow = n))
names(noise) <- sprintf("noise_%02d", seq_len(ncol(noise)))

dat <- data.frame(
  y = 3 * x1 - 2 * x2 + 2 * (x3^2 - 1) + rnorm(n, sd = 1),
  x1 = x1, x2 = x2, x3 = x3, x4_proxy = x4_proxy,
  noise
)
```

这个设计中：

- `x1`、`x2` 通过线性项影响目标。
- `x3` 通过平方项影响目标。理论上，它与目标的线性相关系数为零，但仍包含明显的非线性预测信息。
- `x4_proxy` 没有直接出现在目标生成公式中，但通过与 `x1` 的相关性携带预测信息。
- `noise_01` 至 `noise_10` 在生成机制中与目标独立，有限样本中仍可能偶然出现关联。

### 4.2 先划分数据，再选择特征

```r
set.seed(20261216)
train_id <- sample.int(n, size = floor(0.7 * n))
train <- dat[train_id, , drop = FALSE]
test <- dat[-train_id, , drop = FALSE]
predictors <- setdiff(names(dat), "y")
```

训练集有 420 个观测，测试集有 180 个。后续 Boruta 只接触训练集。

如果先在全量数据上筛选，再划分训练集和测试集，测试集的目标信息已经参与了变量选择，评估就可能过于乐观。这条原则适用于 R，也适用于其他语言。交叉验证时，筛选步骤应放在每个训练折内部重新执行。[数据泄漏说明](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)

### 4.3 运行 Boruta

```r
set.seed(20261217)
boruta_fit <- Boruta::Boruta(
  x = train[, predictors, drop = FALSE],
  y = train$y,
  getImp = Boruta::getImpRfZ,
  pValue = 0.01,
  mcAdj = TRUE,
  maxRuns = 200,
  ntree = 500,
  num.threads = 1,
  holdHistory = TRUE,
  doTrace = 1
)

print(boruta_fit)
```

这里显式指定 `getImpRfZ`，使用 `ranger` 的标准化置换重要性。Boruta 10.0.0 的默认后端已经是 `fru`；显式指定后端，可以避免读者使用不同版本时，不知不觉切换重要性实现。[重要性适配器源代码](https://raw.githubusercontent.com/cran/Boruta/master/R/importance.R)

置换重要性衡量打乱一个特征后，预测表现受到多大影响。它不是回归系数，不能据此判断正负效应；这里的“标准化”也不表示对输入变量做了标准化，更不表示分数必然服从标准正态分布。

| 设置 | 本例的用途 |
|---|---|
| `maxRuns = 200` | 最多进行 200 轮重要性计算，并非每轮树的数量 |
| `ntree = 500` | 每轮随机森林使用 500 棵树 |
| `pValue = 0.01`、`mcAdj = TRUE` | 使用较严格的检验阈值并启用多重比较校正 |
| `holdHistory = TRUE` | 保留重要性历史，用于汇总和绘图 |
| `num.threads = 1` | 使用单线程，配合固定种子控制本例的随机性 |

这些设置是教程参数，不代表对所有任务都最优。固定种子也不能替代软件版本记录。

### 4.4 提取结果和配图

```r
stats <- Boruta::attStats(boruta_fit)
stats[order(-stats$medianImp), ]

selected <- Boruta::getSelectedAttributes(
  boruta_fit, withTentative = FALSE
)
selected

par(mar = c(7, 5, 4, 2) + 0.1)
plot(boruta_fit, las = 2, cex.axis = 0.8)
```

下图由配套脚本实际运行生成。绿色是 `Confirmed`，红色是 `Rejected`，黄色表示 `Tentative`（本次没有）；蓝色展示每轮影子重要性的最小值、均值和最大值的分布。

![Boruta 变量重要性与影子对照](001_outputs/001_importance.png)

箱线图展示的是各轮重要性分数的分布，不是变量效应的置信区间。被拒绝的特征在后续轮次不再正常计算重要性，因此各箱体对应的有效轮次数也可能不同。

## 5. 实际结果：为什么一个噪声变量也被选中了？

本次运行环境为 R 4.5.3、Boruta 10.0.0、ranger 0.18.0。算法在 31 轮后结束，得到 5 个 `Confirmed`、9 个 `Rejected`，没有 `Tentative`。详细数据保存在 [001_feature_decisions.csv](001_outputs/001_feature_decisions.csv)。

| 特征 | 数据生成角色 | 决策 | 重要性中位数 |
|---|---|---|---:|
| `x2` | 直接信号 | Confirmed | 43.573 |
| `x1` | 直接信号 | Confirmed | 39.374 |
| `x3` | 非线性直接信号 | Confirmed | 34.647 |
| `x4_proxy` | 相关代理 | Confirmed | 20.705 |
| `noise_07` | 独立噪声 | Confirmed | 2.847 |
| 其余 9 个噪声变量 | 独立噪声 | Rejected | 见结果文件 |

这里有三个值得关注的现象。

**第一，非线性信号被发现了。** `x3` 通过平方项影响目标；只检查线性相关，可能错过这种关系。

**第二，相关代理被保留了。** `x4_proxy` 不在目标生成公式里，但与 `x1` 相关，所以它的入选符合“寻找预测相关信息”的目标。不能因为它被确认，就断言它对结果存在独立的因果作用。

**第三，出现了一个假阳性。** 我们知道 `noise_07` 在生成机制中是噪声，但它仍被确认。这说明当前样本和模型下的统计证据，可能与总体生成机制不一致。多轮重训仍然是在同一训练集上进行，并不会凭空产生新的独立样本。

这不是把 `noise_07` 改名为“弱信号”的理由，也不应通过反复更换随机种子来挑选更漂亮的教程结果。`pValue = 0.01` 不能解释为“每个入选变量有 99% 的概率是真的”，也不能据此保证最终列表中不会有噪声。

本例中选中了 10 个噪声变量中的 1 个，但**一次实验的这个比例不是算法总体假阳性率的估计结论**。若要研究稳定性，应预先设计多次独立模拟或训练集内重采样，报告选择频率和不确定性；不能使用测试集结果来反复调整筛选规则。

## 6. 筛选之后，预测效果会变好吗？

特征筛选与预测评估是两件事。我们预先定义两个随机森林模型：一个使用全部 14 个特征，另一个只使用 5 个 `Confirmed` 特征，均在训练集上拟合，再在测试集上评估。

```r
fit_rf <- function(features) {
  ranger::ranger(
    x = train[, features, drop = FALSE],
    y = train$y,
    num.trees = 500,
    num.threads = 1,
    seed = 20261218
  )
}

all_model <- fit_rf(predictors)
pred_all <- predict(
  all_model, data = test[, predictors, drop = FALSE]
)$predictions

rmse <- function(observed, predicted) {
  sqrt(mean((observed - predicted)^2))
}
rmse(test$y, pred_all)

if (length(selected) > 0L) {
  selected_model <- fit_rf(selected)
  pred_selected <- predict(
    selected_model, data = test[, selected, drop = FALSE]
  )$predictions
  print(rmse(test$y, pred_selected))
} else {
  message("没有 Confirmed 特征，跳过筛选后模型。")
}
```

本次运行的结果如下，完整脚本同时计算 MAE 和测试集 $R^2 = 1 - SSE/SST$：

| 模型 | 特征数 | RMSE ↓ | MAE ↓ | 测试集 R² ↑ |
|---|---:|---:|---:|---:|
| 全部特征 | 14 | 2.680 | 1.958 | 0.678 |
| Boruta 确认特征 | 5 | 2.127 | 1.501 | 0.797 |

![全部特征与 Boruta 确认特征的测试集预测](001_outputs/001_test_predictions.png)

每个点是一个测试样本，横轴是真实值，纵轴是预测值；红色虚线表示预测值等于真实值。图和指标均来自 [001_test_predictions.csv](001_outputs/001_test_predictions.csv) 与 [001_test_metrics.csv](001_outputs/001_test_metrics.csv)。

本次划分中，筛选后的模型误差更低，但这只是一次固定实验。两组模型使用了默认 `mtry`，它会随特征数改变；因此这不是隔离了所有其他因素的严格性能对照，也不足以证明 Boruta 普遍提升预测精度。若要比较方法，需要在训练数据中进行完整流程的交叉验证和调参，并将最终测试集留到最后使用。

请特别注意：**预测误差下降与存在一个噪声误选，可以同时发生。** “模型预测得更好”不能反过来证明每个入选变量都是真实信号。

## 7. 用于自己的数据时，先明确这些问题

### 任务是回归还是分类？

本例的 `y` 是数值型，因而执行回归。分类任务应把目标变量设为因子。例如一个用 0/1 编码的分类标签，应先写成 `factor(label)`，避免被当作连续数值进行回归。

### 哪些列可以进入筛选？

先明确目标列和预测时能够获得的候选特征。样本编号、文件名、分组标记以及由结局计算得到的变量，都不应不加判断地纳入 `x`。本例导出的数据包含 `sample_id` 和 `split`，它们用于追踪结果，不是模型特征。

### 有缺失值、重复测量或时间结构吗？

本例没有缺失值，且观测独立。真实数据如果需要填补缺失值，应只从训练数据学习填补规则，再应用于验证或测试数据。存在同一受试者的多次测量、地点聚集或时间顺序时，训练测试划分也要反映实际预测场景；普通随机拆分可能高估泛化能力。影子变量的逐列随机置换同样需要结合数据的依赖结构审视，不能机械照搬。

### 怎样处理不确定与相关变量？

保留 `Tentative` 的原始记录；需要时增加迭代，或在训练集内部研究稳定性。高度相关的变量可能共享预测信息，也会影响重要性的分配，不宜仅凭一张重要性排名给它们排出“独立作用大小”。

### 分析记录应该保存什么？

至少记录随机种子、训练测试划分、Boruta 参数、重要性后端、软件版本，以及未经后处理的决策。本文脚本会保存这些信息和两张配图；正式研究还应记录数据处理步骤和预先设定的分析规则。

## 8. 复现与参考资料

下载本篇文章同目录的 [001_boruta_demo.R](001_boruta_demo.R)，安装依赖后，在脚本所在目录运行：

```sh
Rscript 001_boruta_demo.R
```

或者在 R / RStudio 中运行：

```r
source("001_boruta_demo.R", chdir = TRUE)
```

结果会写入 `001_outputs/`；再次运行会覆盖该示例同名输出。运行不会自动安装软件包。正文使用的是本次实际运行结果，不同软件版本或随机种子可能得到不同结果。

- Kursa, M. B., & Rudnicki, W. R. (2010). [Feature Selection with the Boruta Package](https://www.jstatsoft.org/article/view/v036i11). *Journal of Statistical Software*, 36(11), 1–13. DOI: 10.18637/jss.v036.i11。
- [Boruta 官方参考手册](https://cran.r-project.org/web/packages/Boruta/refman/Boruta.html)：参数、三类决策与 `TentativeRoughFix`。
- [Boruta 算法源代码](https://raw.githubusercontent.com/cran/Boruta/master/R/Boruta.R)与[重要性适配器](https://raw.githubusercontent.com/cran/Boruta/master/R/importance.R)：核对实际比较与后端实现。
- [ranger 官方参考手册](https://cran.r-project.org/web/packages/ranger/refman/ranger.html)：随机森林及预测接口。
- [scikit-learn：数据泄漏与特征选择](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)：说明筛选为何应限定在训练数据内。
