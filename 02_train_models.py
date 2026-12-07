"""Compare two classifiers on the local UCI Adult dataset."""

import argparse
from pathlib import Path

import pandas as pd
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
    "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
    "hours-per-week", "native-country", "income",
]
NUMERICAL = [
    "age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week",
]
CATEGORICAL = [name for name in COLUMNS[:-1] if name not in NUMERICAL]
SEED = 42
THRESHOLD = 0.50


def load_split(path):
    data = pd.read_csv(
        path, names=COLUMNS, comment="|", skipinitialspace=True, na_values="?",
    )
    label = data.pop("income").str.strip().str.rstrip(".")
    target = label.map({"<=50K": 0, ">50K": 1})
    if target.isna().any():
        raise ValueError(f"Missing or unexpected income label in {path}")
    return data, target.astype(int)


def preprocessor(scale_numeric):
    numeric_steps = [SimpleImputer(strategy="median")]
    if scale_numeric:
        numeric_steps.append(StandardScaler())
    return ColumnTransformer([
        ("numeric", make_pipeline(*numeric_steps), NUMERICAL),
        ("categorical", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ), CATEGORICAL),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report_path = args.report or args.data_dir / "02_model_comparison.md"

    features, labels = load_split(args.data_dir / "adult.data")
    x_test, y_test = load_split(args.data_dir / "adult.test")
    x_train, x_val, y_train, y_val = train_test_split(
        features, labels, test_size=0.20, stratify=labels, random_state=SEED,
    )
    evaluations = {"Validation": (x_val, y_val), "Test": (x_test, y_test)}
    models = {
        "Logistic Regression": make_pipeline(
            preprocessor(scale_numeric=True),
            LogisticRegression(max_iter=2000, random_state=SEED),
        ),
        "XGBoost": make_pipeline(
            preprocessor(scale_numeric=False),
            XGBClassifier(
                objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                n_estimators=200, max_depth=4, learning_rate=0.1,
                random_state=SEED, n_jobs=4,
            ),
        ),
    }
    lines = [
        "# Adult income model comparison",
        "",
        "The positive class is annual income above $50,000. The models use all 14 original predictors, including race and sex. Rows are evaluated without sample weights.",
        "",
        "## Data splits",
        "",
        "Training and validation are a stratified 80/20 split of the local UCI file `adult.data` (seed 42). The original `adult.test` is held out for final evaluation.",
        "",
        "| Split | Rows | Income ≤ $50,000 | Income > $50,000 | Positive share |",
        "|---|---:|---:|---:|---:|",
    ]
    for split, target in [("Train", y_train), ("Validation", y_val), ("Test", y_test)]:
        lines.append(
            f"| {split} | {len(target):,} | {(target == 0).sum():,} | "
            f"{target.sum():,} | {target.mean():.2%} |"
        )
    lines.extend([
        "",
        "## Preprocessing and training",
        "",
        "The loader treats question marks as missing predictors and normalizes income labels by removing trailing periods. Each pipeline learns numeric medians, categorical modes, and one-hot categories from training rows only. Unknown categories are ignored. Logistic Regression also standardizes numeric predictors using training statistics. XGBoost uses 200 trees with maximum depth 4 and a learning rate of 0.1.",
        "",
        "Both models are fitted once on the training split with fixed settings. ROC-AUC uses predicted probabilities. F1, precision, recall, and confusion matrices use a fixed 0.50 threshold for the positive class.",
        "",
        "## Metrics",
        "",
        "| Split | Model | ROC-AUC | F1 | Precision | Recall |",
        "|---|---|---:|---:|---:|---:|",
    ])
    matrices = []
    for name, pipeline in models.items():
        pipeline.fit(x_train, y_train)
        for split, (x_eval, y_eval) in evaluations.items():
            probability = pipeline.predict_proba(x_eval)[:, 1]
            prediction = probability >= THRESHOLD
            auc = roc_auc_score(y_eval, probability)
            f1 = f1_score(y_eval, prediction)
            precision = precision_score(y_eval, prediction, zero_division=0)
            recall = recall_score(y_eval, prediction, zero_division=0)
            lines.append(
                f"| {split} | {name} | {auc:.4f} | {f1:.4f} | "
                f"{precision:.4f} | {recall:.4f} |"
            )
            tn, fp, fn, tp = confusion_matrix(y_eval, prediction, labels=[0, 1]).ravel()
            assert tn + fp + fn + tp == len(y_eval)
            matrices.append(f"| {split} | {name} | {tn:,} | {fp:,} | {fn:,} | {tp:,} |")
    lines.extend([
        "",
        "## Confusion matrices",
        "",
        "Matrix rows are actual classes and columns are predicted classes. The four counts below are listed in row order (negative first).",
        "",
        "| Split | Model | True negative | False positive | False negative | True positive |",
        "|---|---|---:|---:|---:|---:|",
        *matrices,
        "",
        f"Versions used: pandas {pd.__version__}, scikit-learn {sklearn.__version__}, XGBoost {xgboost.__version__}.",
    ])
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report_path)


if __name__ == "__main__":
    main()
