# 001 博客文件与运行说明

文章：[Boruta：让特征与随机对照竞争——原理与 R 语言实践](001_boruta.md)

## 文件

| 文件 | 用途 |
|---|---|
| `001_boruta.md` | 可发布到 GitHub 的中文博客，含原理、R 代码、实测结果和参考链接 |
| `001_boruta_demo.R` | 完整可执行脚本；生成数据、筛选、评估并导出结果 |
| `001_README.md` | 本说明 |
| `001_outputs/001_importance.png` | 博客中的 Boruta 重要性图 |
| `001_outputs/001_test_predictions.png` | 博客中的测试集预测图 |
| `001_outputs/001_simulated_data.csv` | 模拟数据及训练测试标记；sample_id 和 split 不作为预测变量 |
| `001_outputs/001_feature_decisions.csv` | 原始三分类决策与重要性摘要 |
| `001_outputs/001_selected_features.csv` | 仅包含 Confirmed 特征的名单 |
| `001_outputs/001_test_metrics.csv` | 两个模型的测试集指标 |
| `001_outputs/001_test_predictions.csv` | 测试样本的真实值和预测值 |
| `001_outputs/001_boruta_fit.rds` | 原始 Boruta 对象，可用 readRDS() 读取 |
| `001_outputs/001_run_summary.txt` | 参数、种子、决策与评估摘要 |
| `001_outputs/001_package_versions.csv` | 直接依赖版本 |
| `001_outputs/001_sessionInfo.txt` | 本次完整 R 会话环境 |

## 在 R / RStudio 中运行

首次安装依赖：

```r
install.packages(c("Boruta", "ranger"), repos = "https://cloud.r-project.org")
```

运行脚本：

```r
source(
  "E:/LLM_workspace/regular/knowledge-base/001_boruta_demo.R",
  chdir = TRUE
)
```

脚本不自动安装依赖；缺少包时会给出安装提示。命令行运行时输出位于脚本旁的 `001_outputs`；使用 `source()` 时请保留 `chdir = TRUE`。重复运行会覆盖此示例的同名输出。

## 在本机 PowerShell 中运行

如果已经把 Rscript 加入 PATH，可在本目录执行 `Rscript 001_boruta_demo.R`。本机也可以直接使用：

```powershell
& 'D:\R-4.5.3\bin\Rscript.exe' --vanilla 'E:\LLM_workspace\regular\knowledge-base\001_boruta_demo.R'
```

本次验证将新增依赖安装在临时库 `D:\Temp\001_boruta_library`，未改变系统 R 库。在该临时库仍存在时，可以这样复用：

```powershell
$env:R_LIBS_USER = 'D:\Temp\001_boruta_library'
& 'D:\R-4.5.3\bin\Rscript.exe' --vanilla 'E:\LLM_workspace\regular\knowledge-base\001_boruta_demo.R'
```

临时库可能被系统清理，长期使用请按前述方法安装到自己的常规 R 库。

## 已完成的验证

2026-12-15，使用 R 4.5.3、Boruta 10.0.0、ranger 0.18.0 实际运行完成；两张 PNG 已检查。

- 600 个样本，训练集 420、测试集 180；14 个候选特征。
- 31 轮后得到 5 个 Confirmed、9 个 Rejected、0 个 Tentative。
- `noise_07` 是本次误选的独立噪声变量，正文保留并讨论该现象。
- 全特征与筛选后模型的测试 RMSE 分别为 2.680368、2.126596。
- 本机 R 启动时提示部分 `C.UTF-8` locale 设置失败，示例仍正常退出并生成全部结果。脚本和图中文字使用 ASCII，中文正文以 UTF-8 保存。

## 发布到 GitHub

保持这些文件的相对位置上传即可。为使正文中的配图及数据链接完整，建议一并上传 `001_outputs`。

仓库首页目录可加入：

```markdown
- [001｜Boruta：让特征与随机对照竞争——原理与 R 语言实践](001_boruta.md)
```

文章和脚本已准备在本地，本次未向 GitHub 发布。
