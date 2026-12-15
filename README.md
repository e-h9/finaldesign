# 乳腺肿瘤预测系统

这是一个机器学习课程设计项目，采用 Wisconsin Diagnostic Breast Cancer 数据集。

项目采用两阶段串联管线：

1. **第一阶段 — K-means 聚类**：在训练集上拟合 K-means（`k=2`），为每个样本生成一个簇号，作为第 31 个特征 `cluster_label`。诊断标签不参与聚类拟合。
2. **第二阶段 — 监督分类**：把 30 个原始特征连同聚类特征一起，分别送入逻辑回归和随机森林训练分类模型，为新样本预测良性或恶性。

网页的"聚类探索"页对全量数据另做一次独立的无监督分析（轮廓系数、簇构成、异常候选），用于观察数据分布；真正进入分类模型的聚类特征来自第一阶段，两者用途不同。

## 项目结构

```text
breast-tumor-prediction/
├── app.py
├── data/
│   └── breast_cancer.csv       # 运行准备命令后生成
├── models/                     # 训练后生成分类器、聚类器、元数据和评估结果
├── src/
│   ├── config.py
│   ├── data.py
│   ├── clustering.py
│   ├── evaluate.py
│   ├── train.py
│   └── predict.py
├── requirements.txt
└── README.md
```

## 运行

在项目根目录执行下面的命令。Windows PowerShell 可以使用项目现有的 `.venv`。

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.data --export
python -m src.train
streamlit run app.py
```

如果 PowerShell 禁止执行激活脚本，也可以直接使用：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.data --export
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## 数据说明

数据集包含 569 个样本、30 个数值特征和一个 `diagnosis` 标签列。项目统一使用 `0 = 良性`、`1 = 恶性`。CSV 由 scikit-learn 内置的 WDBC 数据集导出，原始数据来源是 UCI Breast Cancer Wisconsin Diagnostic 数据集。

## 设计要点

### 聚类特征生成（第一阶段）

`src/clustering.py` 的 `fit_cluster_feature` **只在训练集**上拟合标准化器和 K-means（`k=2`）；`attach_cluster_feature` 用这组对象给训练集和测试集都贴上簇号，追加为第 31 列 `cluster_label`。关键约束：K-means 绝不能对全量数据或测试集重新 fit，否则会造成数据泄漏、簇号含义漂移。拟合好的聚类器和标准化器保存到 `models/kmeans.joblib` 与 `models/kmeans_scaler.joblib`。

网页"聚类探索"页使用 `run_kmeans_exploration` 对全量数据做独立的探索分析：计算 `k=2~6` 的轮廓系数、统计两簇良恶性比例、按到簇中心距离列出异常候选。这部分仅用于可视化观察，不参与分类。

### 分类训练（第二阶段）

`src/train.py` 先做分层划分（8:2），再执行第一阶段生成聚类特征，然后用 **30 个原始特征 + 1 个聚类特征共 31 列**训练两个模型。逻辑回归使用 `StandardScaler + LogisticRegression` 流水线，随机森林使用 `RandomForestClassifier`。两个分类器、聚类器及其标准化器、特征顺序元数据都保存到 `models/`。

### 新样本预测

`src/predict.py` 只需用户提供 30 个原始特征。它加载训练时保存的聚类器和标准化器，为新样本自动计算簇号、拼成 31 列（顺序与训练一致），再送入选定的分类器输出良恶性概率。`app.py` 提供数据集样本选择和 CSV 上传两种输入方式。

## 实验结果

测试集 114 个样本（良性 71、恶性 43），以恶性为正类。下表对比"仅用 30 个原始特征"与"30 原始特征 + 聚类特征"两种方案：

| 模型 | 方案 | 准确率 | 恶性召回率 | 特异度 | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| 逻辑回归 | 30 特征（基线） | 0.9737 | 0.9524 | 0.9861 | 0.9639 | 0.9957 |
| 逻辑回归 | 31 特征（串联） | 0.9649 | 0.9286 | 0.9861 | 0.9512 | 0.9914 |
| 随机森林 | 30 特征（基线） | 0.9649 | 0.9048 | 1.0000 | 0.9500 | 0.9970 |
| 随机森林 | 31 特征（串联） | 0.9737 | 0.9286 | 1.0000 | 0.9630 | 0.9960 |

两次实验使用相同的数据划分（`random_state=42`、分层 8:2）和相同的模型参数，唯一变量是是否加入聚类特征，因此对比是公平的。

结论：

- 引入聚类特征后，**随机森林的准确率和恶性召回率均有提升**（0.9649 → 0.9737，0.9048 → 0.9286），说明 K-means 生成的无监督分组为模型补充了有效信息。
- 逻辑回归指标略有下降，两种特征方案整体表现接近。这可能与线性模型对簇号这种离散特征的敏感性有关。
- 随机森林在两个方案下都保持了 1.0000 的特异度，即没有把良性误判为恶性。

### 模型效果可视化对比

网页"模型评估"页提供三张图表，用统一配色（逻辑回归蓝、随机森林青）直观对比两个模型：

- **ROC 曲线对比（核心，页首）**：两个模型的曲线画在同一张图里，加粗显示并填充曲线下面积（面积即 AUC 的直观含义），图内直接标注各自 AUC 数值，附随机猜测对角线。曲线数据来自 `models/predictions.csv`（训练时保存的测试集逐样本真实标签与两模型恶性概率）。
- **六项指标分组柱状图**：准确率、精确率、召回率、特异度、F1、AUC 逐项并排对比，柱顶标注具体数值。
- **混淆矩阵并排**：两个模型各一张热力图，重点看漏诊（真实恶性预测为良性）与误诊（真实良性预测为恶性）的数量。

图表使用 Altair 渲染（`requirements.txt` 已包含），数据分别来自 `models/metrics.csv` 和 `models/predictions.csv`。

复现实验只需重新运行 `python -m src.train`，结果会打印在终端并写入 `models/metrics.csv` 与 `models/predictions.csv`。

## 答辩要点

- **为什么用 K-means**：它是一种无监督方法，不需要诊断标签就能发现样本在特征空间中的自然分组，用来检验细胞核形态是否本身就隐含良恶性结构。
- **为什么只在训练集 fit**：避免数据泄漏。若先用全量数据聚类再划分，测试集信息会提前进入训练过程，导致指标虚高、结果不可信。
- **两种分类器的差异**：逻辑回归简单可解释、输出线性决策边界；随机森林能捕捉非线性关系、抗过拟合能力更强，本实验中表现也更好。
- **项目局限**：样本量仅 569 条、来自单一机构；模型输出仅作辅助参考，不能替代临床诊断。

## 注意事项

这是课程设计演示系统。数据特征来自细针穿刺图像中的细胞核测量值，模型输出不能替代临床检查和医生诊断。

