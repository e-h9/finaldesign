# 乳腺肿瘤预测系统

这是一个机器学习课程设计项目，采用 Wisconsin Diagnostic Breast Cancer 数据集。

项目把三种算法分成两类职责：

- **K-means** 只用于无监督聚类探索。它观察样本是否自然形成两簇，并通过样本到簇中心的距离寻找异常候选。诊断标签不会参与聚类拟合。
- **逻辑回归和随机森林** 使用诊断标签训练监督分类模型，为新样本预测良性或恶性。

## 项目结构

```text
breast-tumor-prediction/
├── app.py
├── data/
│   └── breast_cancer.csv       # 运行准备命令后生成
├── models/                     # 训练后生成模型和评估结果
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

### K-means 聚类探索

`src/clustering.py` 在标准化后的 30 个特征上运行 K-means。程序会计算多个 `k` 值的轮廓系数，主分析使用 `k=2`，再统计两个簇的良恶性比例。样本到所属簇中心的距离用于列出异常候选。项目没有使用 PCA，聚类直接在 30 维特征空间中完成。

### 分类训练

`src/train.py` 对训练集和测试集做分层划分。逻辑回归使用 `StandardScaler + LogisticRegression` 流水线，随机森林使用 `RandomForestClassifier`。两个模型保存到 `models/`，其中逻辑回归的标准化器也随 Pipeline 一起保存。

### 新样本预测

`src/predict.py` 加载模型元数据，检查输入是否包含完整的 30 个特征，并恢复训练时的特征顺序。`app.py` 提供数据集样本选择和 CSV 上传两种输入方式。

## 注意事项

这是课程设计演示系统。数据特征来自细针穿刺图像中的细胞核测量值，模型输出不能替代临床检查和医生诊断。

