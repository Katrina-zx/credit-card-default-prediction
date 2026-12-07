# 中文运行说明

首页以英文展示项目，包含真实运行的结果表、ROC 曲线和混淆矩阵。

## 两个版本

- **简单版**：`notebooks/01_simple_baseline.ipynb`。七个步骤分别包含说明、代码和已执行输出。配套脚本为 `src/baseline.py`，本次已重跑。
- **扩展版**：`archive/02_original_extended_study.ipynb`。保留原来的聚类、多模型、SHAP 等工作及历史输出；本次没有重跑整个扩展研究。它与简单版的验证方法不同，分数不直接比较。

## 本地运行

进入仓库文件夹后执行：

```bash
python -m pip install -r requirements.txt
python src/baseline.py
```

程序会从 UCI 官方下载公开数据，检查 SHA-256，并缓存到 `data/`。不必手动通过浏览器上传 Excel。下载需要互联网；若已有数据，可以使用：

```bash
python src/baseline.py --data "/你的路径/default of credit card clients.xls"
```

也支持普通 CSV 和保留了首行元数据的 CSV。程序会根据真实列名识别表头，不再固定把所有 CSV 都当成 `header=1`。

## Colab

打开简单版 notebook。若缺少依赖，先运行开头说明中的安装命令，然后从 Step 1 依次运行到 Step 7。第二步会自动下载数据或读取本地缓存，不使用 `files.upload()`。

## 结果

30,000 条记录全部保留；训练集 24,000 条，测试集 6,000 条。ROC-AUC 0.7251、Recall 0.5652、F1 0.5040。ROC-AUC 不是准确率。模型阈值固定为 0.5；标准化和类别编码只使用训练集拟合。

`docs/programming_sample.pdf` 保留所提供的两页申请材料，是当时版本的展示快照。它的示例文件名可能与本地文件不同；实际运行优先使用上面的脚本或 notebook。

数据来源、许可和变换规则见 `data/README.md`。原扩展研究的技术限制见 `archive/README.md`。这份项目整理与简单版适配使用了 AI 协助，请据实描述个人参与。
