"""Export publication figures for the Adult income XGBoost model."""
import argparse
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from xgboost import DMatrix, XGBClassifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("training", args.data_dir / "02_train_models.py")
    training = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(training)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    features, labels = training.load_split(args.data_dir / "adult.data")
    x_test, y_test = training.load_split(args.data_dir / "adult.test")
    x_train, _, y_train, _ = train_test_split(
        features, labels, test_size=0.20, stratify=labels, random_state=training.SEED,
    )
    tree = make_pipeline(training.preprocessor(False), XGBClassifier(
        objective="binary:logistic", eval_metric="logloss", tree_method="hist",
        n_estimators=200, max_depth=4, learning_rate=0.1,
        random_state=training.SEED, n_jobs=4,
    ))
    tree.fit(x_train, y_train)
    preprocessor, estimator = tree.steps[0][1], tree.steps[1][1]
    booster = estimator.get_booster()
    matrix = DMatrix(preprocessor.transform(x_test), nthread=4)
    contributions = booster.predict(matrix, pred_contribs=True)
    margins = booster.predict(matrix, output_margin=True)
    np.testing.assert_allclose(contributions.sum(axis=1), margins, atol=2e-5)
    encoder = preprocessor.named_transformers_["categorical"].named_steps["onehotencoder"]
    names = training.NUMERICAL + training.CATEGORICAL
    widths = [1] * len(training.NUMERICAL) + [len(group) for group in encoder.categories_]
    starts = np.cumsum([0] + widths[:-1])
    shap = np.add.reduceat(contributions[:, :-1], starts, axis=1)
    np.testing.assert_allclose(shap.sum(axis=1) + contributions[:, -1], margins, atol=2e-5)
    gain_scores = booster.get_score(importance_type="total_gain")
    gain = np.add.reduceat(
        [gain_scores.get(f"f{i}", 0.0) for i in range(sum(widths))], starts,
    )
    importance = np.abs(shap).mean(axis=0)
    rank = np.argsort(importance)[::-1]

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#202830", "text.color": "#202830",
        "pdf.fonttype": 42, "savefig.facecolor": "white",
    })
    display = dict(zip(names, [
        "Age", "Final weight", "Education level (numeric)", "Capital gain",
        "Capital loss", "Hours per week", "Work class", "Education category",
        "Marital status", "Occupation", "Relationship", "Race", "Sex",
        "Native country",
    ]))
    rng = np.random.default_rng(42)
    sample = rng.choice(len(x_test), 3000, replace=False)
    fig, ax = plt.subplots(figsize=(7.1, 5.2), layout="constrained")
    for row, feature in enumerate(rank[::-1]):
        ax.scatter(shap[sample, feature], row + rng.uniform(-0.24, 0.24, len(sample)),
                   s=4, alpha=0.22, color="#006b75", linewidths=0, rasterized=True)
    ax.set_yticks(range(len(names)), [display[names[i]] for i in rank[::-1]])
    ax.axvline(0, color="#465463", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dce3e7", linewidth=0.6)
    ax.set_xlabel("SHAP contribution to predicted log-odds of income > $50,000")
    export(fig, output, "figure_1_shap_summary")

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 4.9), sharey=True, layout="constrained")
    for ax, values, title, label, color in [
        (axes[0], importance, "A   Held-out SHAP", "Mean absolute SHAP (log-odds)", "#006b75"),
        (axes[1], 100 * gain / gain.sum(), "B   Training split gain", "Share of total gain (%)", "#394c77"),
    ]:
        order = rank[::-1]
        ax.barh(range(len(names)), values[order], height=0.65, color=color)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=10)
        ax.set_xlabel(label)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dce3e7", linewidth=0.6)
    axes[0].set_yticks(range(len(names)), [display[names[i]] for i in rank[::-1]])
    axes[1].tick_params(axis="y", left=False)
    export(fig, output, "figure_2_feature_importance")


def export(fig, output, name):
    for extension in ("pdf", "png"):
        fig.savefig(output / f"{name}.{extension}", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
