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

## 注意事项

这是课程设计演示系统。数据特征来自细针穿刺图像中的细胞核测量值，模型输出不能替代临床检查和医生诊断。

