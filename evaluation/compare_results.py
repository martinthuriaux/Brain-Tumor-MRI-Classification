
"""
Compare models using saved test predictions.

Expected CSV columns: path, true, predicted.
Run with: python3 -m evaluation.compare_results
"""

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluation.metrics import compute_metrics
from evaluation.plots import (
    plot_confusion_matrix,
    plot_model_comparison,
    plot_mcnemar_table,
)
from evaluation.statistical_tests import compare_models_mcnemar


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "comparison"

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}


def load_predictions(csv_path):
    """Load and validate model predictions."""

    df = pd.read_csv(csv_path)

    required = {"path", "true", "predicted"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"{csv_path}: missing columns {sorted(missing)}")

    df = df[["path", "true", "predicted"]].copy()

    if df.empty:
        raise ValueError(f"{csv_path}: prediction file is empty")

    if df.isna().any().any():
        raise ValueError(f"{csv_path}: missing prediction values")

    df["path"] = df["path"].astype(str).str.replace("\\", "/", regex=False)

    if df["path"].duplicated().any():
        raise ValueError(f"{csv_path}: duplicate image paths")

    for column in ("true", "predicted"):
        df[column] = df[column].astype(str).str.strip()

        unknown = set(df[column]) - set(CLASS_NAMES)
        if unknown:
            raise ValueError(f"{csv_path}: unknown classes {sorted(unknown)}")

    return df


def evaluate_predictions(df, model_name):
    """Compute metrics and save per-class results."""

    y_true = df["true"].map(CLASS_TO_IDX).to_numpy(dtype=int)
    y_pred = df["predicted"].map(CLASS_TO_IDX).to_numpy(dtype=int)

    metrics = compute_metrics(y_true, y_pred, num_classes=len(CLASS_NAMES))

    fig = plot_confusion_matrix(
        metrics["confusion_matrix"],
        CLASS_NAMES,
        save_path=OUTPUT / f"{model_name}_confusion_matrix.png",
    )
    plt.close(fig)

    per_class = pd.DataFrame({
        "class": CLASS_NAMES,
        "precision": metrics["precision_per_class"],
        "recall": metrics["recall_per_class"],
        "f1": metrics["f1_per_class"],
        "support": metrics["support_per_class"],
    })

    per_class.to_csv(OUTPUT / f"{model_name}_per_class.csv", index=False)

    return metrics


def align_predictions(df_a, df_b):
    """Match predictions by image path."""

    if set(df_a["path"]) != set(df_b["path"]):
        raise ValueError("Models were not evaluated on identical image paths.")

    paired = df_a.merge(
        df_b,
        on="path",
        how="inner",
        suffixes=("_a", "_b"),
        validate="one_to_one",
    )

    if not (paired["true_a"] == paired["true_b"]).all():
        raise ValueError("Ground-truth labels disagree between models.")

    return paired


def compare_pair(name_a, df_a, name_b, df_b):
    """Compare two models using McNemar's test."""

    paired = align_predictions(df_a, df_b)

    y_true = paired["true_a"].map(CLASS_TO_IDX).to_numpy()
    pred_a = paired["predicted_a"].map(CLASS_TO_IDX).to_numpy()
    pred_b = paired["predicted_b"].map(CLASS_TO_IDX).to_numpy()

    result = compare_models_mcnemar(y_true, pred_a, pred_b)
    table = result["contingency_table"]

    return {
        "model_a": name_a,
        "model_b": name_b,
        "n_images": len(paired),
        "both_correct": int(table[0, 0]),
        "only_a_correct": int(table[0, 1]),
        "only_b_correct": int(table[1, 0]),
        "both_wrong": int(table[1, 1]),
        "p_value": result["p_value"],
        "significant_at_0_05": result["significant_at_0_05"],
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    files = sorted(RESULTS.glob("*/test_predictions.csv"))

    if not files:
        raise FileNotFoundError("No test_predictions.csv files found in results/")

    predictions = {}
    metrics_by_model = {}
    summary_rows = []

    for file in files:
        model_name = file.parent.name

        print(f"\nEvaluating {model_name}")

        df = load_predictions(file)
        predictions[model_name] = df

        metrics = evaluate_predictions(df, model_name)
        metrics_by_model[model_name] = metrics

        summary_rows.append({
            "model": model_name,
            "n_images": len(df),
            "accuracy": metrics["accuracy"],
            "precision_macro": metrics["precision_macro"],
            "recall_macro": metrics["recall_macro"],
            "f1_macro": metrics["f1_macro"],
        })

        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Macro F1: {metrics['f1_macro']:.4f}")

    pd.DataFrame(summary_rows).to_csv(
        OUTPUT / "model_metrics.csv", index=False
    )

    fig = plot_model_comparison(
        metrics_by_model,
        save_path=OUTPUT / "model_comparison.png",
    )
    plt.close(fig)

    pair_rows = []

    for name_a, name_b in combinations(predictions, 2):
        result = compare_pair(
            name_a, predictions[name_a],
            name_b, predictions[name_b],
        )
        pair_rows.append(result)

        table = np.array([
            [result["both_correct"], result["only_a_correct"]],
            [result["only_b_correct"], result["both_wrong"]],
        ])

        fig = plot_mcnemar_table(
            table,
            name_a,
            name_b,
            result["p_value"],
            save_path=OUTPUT / f"{name_a}_vs_{name_b}_mcnemar_table.png",
        )
        plt.close(fig)


        print(f"\n{name_a} vs {name_b}")
        print(f"McNemar p-value: {result['p_value']:.3e}")

    if pair_rows:
        pd.DataFrame(pair_rows).to_csv(
            OUTPUT / "statistical_comparison.csv", index=False
        )
    else:
        print("\nOnly one model available: paired tests skipped.")

    print(f"\nResults saved in: {OUTPUT}")


if __name__ == "__main__":
    main()
