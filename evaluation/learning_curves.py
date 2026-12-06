
"""
Compare training dynamics of CNN and transfer learning models.

Run:
    python3 -m evaluation.learning_curves
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "comparison"
OUTPUT.mkdir(parents=True, exist_ok=True)

HISTORIES = {
    "CNN": RESULTS / "cnn1" / "training_history.csv",
    "ResNet18": RESULTS / "transfer2" / "training_history.csv",
}

REQUIRED_COLUMNS = {
    "epoch",
    "train_loss",
    "train_accuracy",
    "val_loss",
    "val_accuracy",
    "epoch_seconds",
}


def load_history(path):
    """Load and validate a model's training history."""

    df = pd.read_csv(path)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")

    if df.empty or df[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError(f"{path}: empty or incomplete history")

    if df["epoch"].duplicated().any():
        raise ValueError(f"{path}: duplicate epoch numbers")

    return df.sort_values("epoch").reset_index(drop=True)


def plot_learning_curves(histories, metric, ylabel, filename):
    """Compare training and validation values by epoch."""

    fig, ax = plt.subplots(figsize=(10, 6))

    for name, df in histories.items():
        ax.plot(
            df["epoch"],
            df[f"train_{metric}"],
            linestyle="--",
            label=f"{name} - Training",
        )
        ax.plot(
            df["epoch"],
            df[f"val_{metric}"],
            label=f"{name} - Validation",
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Training and Validation {ylabel}")
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUTPUT / filename, dpi=300)
    plt.close(fig)


def summarize_learning(histories):
    """Summarize convergence, generalization and training cost."""

    rows = []

    for name, df in histories.items():
        best_idx = df["val_accuracy"].idxmax()
        best = df.loc[best_idx]
        final = df.iloc[-1]

        rows.append({
            "model": name,
            "epochs": len(df),
            "best_val_epoch": int(best["epoch"]),
            "best_val_accuracy": float(best["val_accuracy"]),
            "train_accuracy_at_best": float(best["train_accuracy"]),
            "generalization_gap": float(
                best["train_accuracy"] - best["val_accuracy"]
            ),
            "final_train_accuracy": float(final["train_accuracy"]),
            "final_val_accuracy": float(final["val_accuracy"]),
            "final_val_loss": float(final["val_loss"]),
            "total_training_minutes": float(
                df["epoch_seconds"].sum() / 60
            ),
            "mean_epoch_seconds": float(df["epoch_seconds"].mean()),
        })

    return pd.DataFrame(rows)


def main():
    histories = {
        name: load_history(path)
        for name, path in HISTORIES.items()
    }

    plot_learning_curves(
        histories,
        metric="accuracy",
        ylabel="Accuracy (%)",
        filename="learning_accuracy.png",
    )

    plot_learning_curves(
        histories,
        metric="loss",
        ylabel="Loss",
        filename="learning_loss.png",
    )

    summary = summarize_learning(histories)

    summary.to_csv(
        OUTPUT / "learning_summary.csv",
        index=False,
    )

    print("\nLearning comparison:")
    print(summary.to_string(index=False))

    print(f"\nFigures and summary saved in {OUTPUT}")


if __name__ == "__main__":
    main()
