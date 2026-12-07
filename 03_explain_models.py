"""Explain the Adult income models using the original held-out test split."""
import argparse
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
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
    logistic = make_pipeline(training.preprocessor(True), LogisticRegression(
        max_iter=2000, random_state=training.SEED,
    ))
    tree = make_pipeline(training.preprocessor(False), XGBClassifier(
        objective="binary:logistic", eval_metric="logloss", tree_method="hist",
        n_estimators=200, max_depth=4, learning_rate=0.1,
        random_state=training.SEED, n_jobs=4,
    ))
    for model in (logistic, tree):
        model.fit(x_train, y_train)
    probability = tree.predict_proba(x_test)[:, 1]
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
    rng = np.random.default_rng(42)
    sample = rng.choice(len(x_test), 3000, replace=False)
    fig, ax = plt.subplots(figsize=(10, 7), layout="constrained")
    for row, feature in enumerate(rank[::-1]):
        ax.scatter(shap[sample, feature], row + rng.uniform(-0.24, 0.24, len(sample)),
                   s=7, alpha=0.19, color="#146875", linewidths=0, rasterized=True)
    ax.set_yticks(range(len(names)), [names[i] for i in rank[::-1]])
    ax.axvline(0, color="#333333", linewidth=1)
    ax.set(xlabel="SHAP contribution to log-odds of income above $50K",
           title="XGBoost SHAP summary | 3,000 held-out rows")
    fig.savefig(output / "03_shap_summary.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 7), layout="constrained")
    for ax, values, title, label in [
        (axes[0], importance, "Held-out SHAP importance", "Mean absolute contribution (log-odds)"),
        (axes[1], 100 * gain / gain.sum(), "Training split gain", "Share of total gain (%)"),
    ]:
        order = np.argsort(values)
        ax.barh([names[i] for i in order], values[order], color="#146875")
        ax.set(xlabel=label, title=title)
    fig.savefig(output / "03_feature_importance.png", dpi=160)
    plt.close(fig)

    actual = y_test.to_numpy()
    predicted = probability >= training.THRESHOLD
    lines = [
        "# Adult income model explanations and error analysis",
        "",
        "XGBoost and Logistic Regression were refitted with the settings from Step 2 using the same training rows. All prediction explanations and subgroup metrics use the original 16,281 test rows. Income above $50,000 is the positive class and the cutoff is 0.50.",
        "",
        "## Global explanations",
        "",
        "![XGBoost SHAP summary](03_shap_summary.png)",
        "",
        "![XGBoost SHAP and gain importance](03_feature_importance.png)",
        "",
        "XGBoost computed exact TreeSHAP contributions in log-odds space. One-hot contributions are summed within each original feature before taking absolute values. The summary plot shows a seeded sample of 3,000 test rows and orders features by mean absolute SHAP across the full test set. Total gain measures the training-objective improvements of splits and is summed across one-hot columns. Rankings can differ because these measures answer different questions.",
        "",
        "Top five by mean absolute SHAP: " + ", ".join(names[i] for i in rank[:5]) + ".",
        "",
        "Top five by total gain: " + ", ".join(names[i] for i in np.argsort(gain)[::-1][:5]) + ".",
        "",
        "## Individual predictions",
        "",
        "The examples are the nearest-to-threshold true positive, true negative, false positive, and false negative. Row numbers are 1-based within the parsed test data, excluding the comment header. Positive contributions push the score toward income above $50,000. Negative contributions push it toward the lower income class.",
    ]
    for label, observed, decision in [
        ("True positive", 1, True), ("True negative", 0, False),
        ("False positive", 0, True), ("False negative", 1, False),
    ]:
        candidates = np.flatnonzero((actual == observed) & (predicted == decision))
        row = candidates[np.abs(probability[candidates] - training.THRESHOLD).argmin()]
        lines.extend([
            "", f"### {label} | test row {row + 1:,}", "",
            f"Predicted probability: {probability[row]:.4%}. Base log-odds: {contributions[row, -1]:+.4f}. Final log-odds: {margins[row]:+.4f}.",
            "", "| Feature | Observed value | Contribution |", "|---|---|---:|",
        ])
        for i in np.argsort(np.abs(shap[row]))[::-1][:5]:
            lines.append(f"| {names[i]} | {x_test.iloc[row][names[i]]} | {shap[row, i]:+.4f} |")
        top = np.argmax(np.abs(shap[row]))
        direction = "up" if shap[row, top] > 0 else "down"
        lines.append(f"\nThe largest contribution came from {names[top]}, which moved the score {direction}. The combined contributions placed the prediction just {'above' if decision else 'below'} the cutoff.")

    lines.extend([
        "", "## Demographic error rates", "",
        "Rates are unweighted. Error is (FP + FN) / all rows. FPR uses actual negatives and FNR uses actual positives. Groups use the dataset's recorded labels. Small denominators make some rates sensitive to individual errors.",
    ])
    for attribute in ("sex", "race"):
        lines.extend([
            "", f"### {attribute.capitalize()}", "",
            "| Group | Model | Rows | Actual ≤ $50K | Actual > $50K | Error | FPR | FNR |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        predictions = {"Logistic Regression": logistic.predict_proba(x_test)[:, 1] >= training.THRESHOLD,
                       "XGBoost": predicted}
        for group in sorted(x_test[attribute].unique()):
            mask = x_test[attribute].to_numpy() == group
            group_actual = actual[mask].astype(bool)
            for model, decisions in predictions.items():
                chosen = decisions[mask]
                error = (chosen != group_actual).mean()
                fpr = chosen[~group_actual].mean()
                fnr = (~chosen[group_actual]).mean()
                lines.append(
                    f"| {group} | {model} | {mask.sum():,} | {(~group_actual).sum():,} | "
                    f"{group_actual.sum():,} | {error:.2%} | {fpr:.2%} | {fnr:.2%} |"
                )

    absolute = np.abs(shap)
    bootstrap = np.array([
        absolute[rng.integers(len(shap), size=len(shap))].mean(axis=0)
        for _ in range(200)
    ])
    ranks = np.argsort(bootstrap, axis=1)[:, ::-1]
    overlap = np.isin(ranks[:, :5], rank[:5]).sum(axis=1)
    lines.extend([
        "", "## Stability and limitations", "",
        f"In 200 seeded bootstrap resamples of the test rows, the same top-five set appeared in {(overlap == 5).sum()} resamples. Mean overlap was {overlap.mean():.2f} of five.",
        "", "| Feature | Mean absolute SHAP | Bootstrap 95% interval | Top-five frequency |",
        "|---|---:|---:|---:|",
    ])
    for i in rank[:5]:
        low, high = np.percentile(bootstrap[:, i], [2.5, 97.5])
        frequency = (ranks[:, :5] == i).any(axis=1).mean()
        lines.append(f"| {names[i]} | {importance[i]:.4f} | {low:.4f}–{high:.4f} | {frequency:.1%} |")
    lines.extend([
        "",
        "- The bootstrap tests sensitivity to which test rows are sampled while keeping the fitted model fixed. It does not measure stability across model refits, time periods, or populations.",
        "- Correlated predictors such as education and education-num can share or swap attribution. SHAP explains this model's score and does not establish causal effects.",
        "- Near-cutoff examples are intentionally sensitive to the decision threshold and are illustrative. The reported subgroup gaps are descriptive, use a common threshold, and lack uncertainty intervals. Differences in positive-class prevalence affect overall error comparisons.",
        "- Both models use race and sex as features. These sex and race comparisons are marginal and do not assess intersectional groups or establish fairness.",
    ])
    (output / "03_explainability_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
