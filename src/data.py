"""数据集读取、校验、标签统一和训练集划分。"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DATA_PATH, RANDOM_STATE, TARGET_COLUMN, TEST_SIZE


def _to_snake_case(value: str) -> str:
    """把数据集原始特征名转换成稳定的 Python 风格列名。"""

    value = value.strip().lower().replace("/", " ")
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_")


def export_builtin_dataset(output_path: Path = DATA_PATH) -> Path:
    """把 scikit-learn 内置的 WDBC 数据集导出成项目使用的 CSV 文件。"""

    from sklearn.datasets import load_breast_cancer

    dataset = load_breast_cancer()
    feature_names = [_to_snake_case(name) for name in dataset.feature_names]

    # scikit-learn 的原始编码是 0=恶性、1=良性。
    # 项目统一成 0=良性、1=恶性，便于把恶性设为重点类别。
    diagnosis = (dataset.target == 0).astype(int)
    frame = pd.DataFrame(dataset.data, columns=feature_names)
    frame[TARGET_COLUMN] = diagnosis

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path


def _normalize_diagnosis(series: pd.Series) -> pd.Series:
    """兼容数字标签以及常见的 WDBC 字符标签。"""

    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="raise").astype(int)
        if not set(numeric.unique()).issubset({0, 1}):
            raise ValueError("diagnosis 数字标签必须只包含 0 和 1")
        return numeric

    normalized = series.astype(str).str.strip().str.lower()
    mapping = {
        "b": 0,
        "benign": 0,
        "良性": 0,
        "m": 1,
        "malignant": 1,
        "恶性": 1,
    }
    unknown = sorted(set(normalized) - set(mapping))
    if unknown:
        raise ValueError(f"无法识别 diagnosis 标签: {unknown}")
    return normalized.map(mapping).astype(int)


def validate_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """校验 CSV 结构，并返回统一标签后的副本。"""

    if frame.empty:
        raise ValueError("数据集为空")
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"数据集必须包含 {TARGET_COLUMN!r} 列")

    feature_columns = [column for column in frame.columns if column != TARGET_COLUMN]
    if len(feature_columns) != 30:
        raise ValueError(
            f"当前数据集需要包含 30 个特征列，实际发现 {len(feature_columns)} 个"
        )
    if frame[feature_columns].isnull().any().any():
        raise ValueError("特征列包含缺失值，请先处理缺失数据")

    checked = frame.copy()
    for column in feature_columns:
        checked[column] = pd.to_numeric(checked[column], errors="raise")
    checked[TARGET_COLUMN] = _normalize_diagnosis(checked[TARGET_COLUMN])
    return checked


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """读取项目 CSV。文件不存在时给出明确提示。"""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"找不到数据文件 {path}。请先运行 `python -m src.data --export`。"
        )
    return validate_dataset(pd.read_csv(path))


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """返回特征列，保持 CSV 中原有顺序。"""

    return [column for column in frame.columns if column != TARGET_COLUMN]


def prepare_features_target(frame: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """拆分特征矩阵和目标标签。"""

    columns = feature_columns(frame)
    return frame[columns].copy(), frame[TARGET_COLUMN].copy()


def split_dataset(
    frame: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
):
    """按标签分层划分训练集和测试集。"""

    X, y = prepare_features_target(frame)
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="准备乳腺肿瘤 CSV 数据集")
    parser.add_argument(
        "--export",
        action="store_true",
        help="导出 scikit-learn 内置的 WDBC 数据集",
    )
    parser.add_argument(
        "--path",
        type=Path,
        default=DATA_PATH,
        help="CSV 输出路径，默认是 data/breast_cancer.csv",
    )
    args = parser.parse_args()

    if args.export:
        path = export_builtin_dataset(args.path)
        print(f"已生成数据集: {path}")
        return

    frame = load_dataset(args.path)
    print(f"数据集形状: {frame.shape}")
    print(frame[TARGET_COLUMN].value_counts().sort_index())


if __name__ == "__main__":
    main()

