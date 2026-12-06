
"""
MODEL COMPARISON - BRAIN TUMOR MRI CLASSIFICATION

This script loads evaluation results saved by our teammates
and uses our evaluation functions to compare the models.

It:
1. Reads model predictions and true labels from CSV files.
2. Computes classification metrics.
3. Generates confusion matrices and comparison plots.
4. Performs McNemar's test when two models are available.

All models must use the same test images in the same order.
"""
import numpy as np
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from evaluation.metrics import compute_metrics
from evaluation.plots import (
    plot_confusion_matrix,
    plot_model_comparison,
)
from evaluation.statistical_tests import compare_models_mcnemar


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "comparison"
OUTPUT.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]


def load_predictions(csv_path):
    """Read predictions and true labels from a CSV file."""

    df = pd.read_csv(csv_path)

    print("Available columns:", df.columns.tolist())

    return df


def evaluate_predictions(y_true, y_pred, model_name):
    """Compute metrics and save the confusion matrix."""

    results = compute_metrics(
        y_true,
        y_pred,
        num_classes=4,
    )

    # Store labels and predictions for statistical testing
    results["y_true"] = np.asarray(y_true)
    results["y_pred"] = np.asarray(y_pred)

    print(f"\n{model_name}")
    print("Accuracy:", round(results["accuracy"], 4))
    print("Macro F1:", round(results["f1_macro"], 4))

    fig = plot_confusion_matrix(
        results["confusion_matrix"],
        CLASS_NAMES,
        save_path=OUTPUT / f"{model_name}_confusion_matrix.png",
    )

    plt.close(fig)

    return results


def compare_models(results_a, results_b):
    """Compare two models on identical test observations."""

    comparison = {
        "CNN": results_a,
        "Transfer Learning": results_b,
    }

    fig = plot_model_comparison(
        comparison,
        save_path=OUTPUT / "model_comparison.png",
    )

    plt.close(fig)

    statistical_result = compare_models_mcnemar(
        results_a["y_true"],
        results_a["y_pred"],
        results_b["y_pred"],
    )

    print("\nMcNemar's test:")
    print(statistical_result)



if __name__ == "__main__":

    cnn_file = RESULTS / "cnn1" / "test_predictions.csv"

    # Load predictions produced by the trained CNN
    cnn_data = load_predictions(cnn_file)

    # Convert class names into numerical labels
    class_to_idx = {
        name: i for i, name in enumerate(CLASS_NAMES)
    }

    y_true = cnn_data["true"].map(class_to_idx)
    y_pred = cnn_data["predicted"].map(class_to_idx)

    # Check that every class name was recognized
    if y_true.isna().any() or y_pred.isna().any():
        raise ValueError("Unknown class name in predictions CSV.")

    # Compute metrics and generate the confusion matrix
    cnn_results = evaluate_predictions(
        y_true.to_numpy(dtype=int),
        y_pred.to_numpy(dtype=int),
        "CNN",
    )

    print("\nCNN evaluation completed successfully.")
    print("Confusion matrix:")
    print(cnn_results["confusion_matrix"])
