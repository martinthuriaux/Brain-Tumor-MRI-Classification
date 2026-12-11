
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay


def plot_confusion_matrix(cm, class_names, save_path=None):
    """Plot the confusion matrix."""

    cm = np.asarray(cm)

    if cm.shape != (len(class_names), len(class_names)):
        raise ValueError("Matrix size must match class names.")

    fig, ax = plt.subplots(figsize=(8, 6))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names,
    )

    display.plot(ax=ax, cmap="Blues")

    ax.set_title("Confusion Matrix")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def plot_model_comparison(results, save_path=None):
    """Compare classification metrics across models."""

    metric_keys = [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
    ]

    metric_names = ["Accuracy", "Precision", "Recall", "F1-score"]
    model_names = list(results.keys())

    if not model_names:
        raise ValueError("No models provided.")

    x = np.arange(len(metric_keys))
    n_models = len(model_names)
    width = 0.8 / n_models

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, name in enumerate(model_names):
        values = [results[name][key] for key in metric_keys]
        offset = (i - (n_models - 1) / 2) * width

        ax.bar(x + offset, values, width, label=name)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison")
    ax.legend()

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig
def plot_mcnemar_table(table, model_a, model_b, p_value, save_path=None):
    """Plot the 2x2 McNemar contingency table."""

    table = np.asarray(table)

    if table.shape != (2, 2):
        raise ValueError("McNemar table must have shape (2, 2).")

    fig, ax = plt.subplots(figsize=(6, 5))

    image = ax.imshow(table, cmap="Blues")
    fig.colorbar(image, ax=ax)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(
        [f"{model_b} correct", f"{model_b} wrong"],
        rotation=20,
        ha="right",
    )
    ax.set_yticklabels(
        [f"{model_a} correct", f"{model_a} wrong"]
    )

    for i in range(2):
        for j in range(2):
            value = int(table[i, j])
            color = "white" if value > table.max() / 2 else "black"
            ax.text(
                j,
                i,
                str(value),
                ha="center",
                va="center",
                color=color,
                fontsize=12,
                fontweight="bold",
            )

    ax.set_title(f"McNemar Contingency Table\np-value = {p_value:.3e}")
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def plot_errors_by_class(class_table, model_a, model_b, save_path=None):
    """Plot classification outcomes by true class."""

    fig, ax = plt.subplots(figsize=(10, 6))

    outcomes = [
        "both_correct",
        "only_a_correct",
        "only_b_correct",
        "both_wrong",
    ]

    labels = [
        "Both correct",
        f"Only {model_a} correct",
        f"Only {model_b} correct",
        "Both wrong",
    ]

    colors = ["seagreen", "steelblue", "orange", "indianred"]

    bottom = np.zeros(len(class_table))

    for outcome, label, color in zip(outcomes, labels, colors):
        values = class_table[outcome].to_numpy()

        ax.bar(
            class_table["true_class"],
            values,
            bottom=bottom,
            label=label,
            color=color,
        )

        bottom += values

    ax.set_xlabel("True class")
    ax.set_ylabel("Number of images")
    ax.set_title("Classification Outcomes by True Class")
    ax.set_ylim(0, 420)
    ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.15),
    ncol=2,
    frameon=False,
)

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig
