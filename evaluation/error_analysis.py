
"""
ERROR ANALYSIS - BRAIN TUMOR MRI CLASSIFICATION

Compare classification errors between two trained models.

Outputs:
1. Image-by-image comparison
2. Error counts by true class
3. Summary of shared and model-specific errors

Run:
    python3 -m evaluation.error_analysis
"""

from pathlib import Path

import pandas as pd

from evaluation.compare_results import (
    RESULTS,
    OUTPUT,
    CLASS_NAMES,
    load_predictions,
    align_predictions,
)


def analyze_errors(name_a, df_a, name_b, df_b):
    """Compare predictions on identical test images."""

    paired = align_predictions(df_a, df_b)

    correct_a = paired["predicted_a"] == paired["true_a"]
    correct_b = paired["predicted_b"] == paired["true_a"]

    paired["correct_a"] = correct_a
    paired["correct_b"] = correct_b

    paired["outcome"] = "both_wrong"

    paired.loc[
        correct_a & correct_b, "outcome"
    ] = "both_correct"

    paired.loc[
        correct_a & ~correct_b, "outcome"
    ] = "only_a_correct"

    paired.loc[
        ~correct_a & correct_b, "outcome"
    ] = "only_b_correct"

    paired = paired.rename(columns={
        "true_a": "true",
        "predicted_a": f"predicted_{name_a}",
        "predicted_b": f"predicted_{name_b}",
    })

    paired = paired.drop(columns=["true_b"])

    return paired


def summarize_errors(paired, name_a, name_b):
    """Summarize correct and incorrect predictions."""

    categories = [
        "both_correct",
        "only_a_correct",
        "only_b_correct",
        "both_wrong",
    ]

    counts = paired["outcome"].value_counts()

    summary = pd.DataFrame({
        "outcome": categories,
        "count": [int(counts.get(c, 0)) for c in categories],
    })

    summary["percentage"] = (
        100 * summary["count"] / len(paired)
    )

    print(f"\nError comparison: {name_a} vs {name_b}")
    print(summary.to_string(index=False))

    return summary


def errors_by_class(paired):
    """Count each error category for every true class."""

    table = pd.crosstab(
        paired["true"],
        paired["outcome"],
    )

    table = table.reindex(
        index=CLASS_NAMES,
        columns=[
            "both_correct",
            "only_a_correct",
            "only_b_correct",
            "both_wrong",
        ],
        fill_value=0,
    )

    table.index.name = "true_class"

    return table.reset_index()


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    files = sorted(RESULTS.glob("*/test_predictions.csv"))

    if len(files) < 2:
        print("At least two model prediction files are required.")
        return

    from itertools import combinations

    for file_a, file_b in combinations(files, 2):
        name_a = file_a.parent.name
        name_b = file_b.parent.name

        df_a = load_predictions(file_a)
        df_b = load_predictions(file_b)

        paired = analyze_errors(
            name_a, df_a, name_b, df_b
        )

        prefix = f"{name_a}_vs_{name_b}"

        paired.to_csv(
            OUTPUT / f"{prefix}_image_errors.csv",
            index=False,
        )

        summary = summarize_errors(
            paired, name_a, name_b
        )

        summary.to_csv(
            OUTPUT / f"{prefix}_error_summary.csv",
            index=False,
        )

        class_table = errors_by_class(paired)

        class_table.to_csv(
            OUTPUT / f"{prefix}_errors_by_class.csv",
            index=False,
        )

        print(f"\nSaved error analysis for {prefix}")


if __name__ == "__main__":
    main()
