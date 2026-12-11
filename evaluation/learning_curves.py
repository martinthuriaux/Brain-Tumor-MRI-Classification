
"""Compare training dynamics of CNN and transfer learning models."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "comparison"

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
    """Load and validate training history."""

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
    """Compare training and validation curves."""

    fig, ax = plt.subplots(figsize=(10, 6))

    for name, df in histories.items():
        line = ax.plot(
            df["epoch"],
            df[f"train_{metric}"],
            linestyle="--",
            label=f"{name} - Training",
        )[0]

        ax.plot(
            df["epoch"],
            df[f"val_{metric}"],
            color=line.get_color(),
            label=f"{name} - Validation",
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Training and Validation {ylabel}")
    ax.grid(alpha=0.25)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        frameon=False,
    )

    fig.tight_layout()
    fig.savefig(OUTPUT / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def summarize_learning(histories):
    """Summarize learning performance and training time."""

    rows = []

    for name, df in histories.items():
        best = df.sort_values(
            ["val_accuracy", "val_loss", "epoch"],
            ascending=[False, True, True],
        ).iloc[0]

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
    OUTPUT.mkdir(parents=True, exist_ok=True)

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

    summary.to_csv(OUTPUT / "learning_summary.csv", index=False)

    print("\nLearning comparison:")
    print(summary.to_string(index=False))

    print(f"\nFigures and summary saved in {OUTPUT}")


if __name__ == "__main__":
    main()
