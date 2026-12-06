
# Model Evaluation Framework

This folder contains a reusable evaluation framework for the
Brain Tumor MRI Classification project.

## Supported models

The framework evaluates any classification model that exports
test predictions in the required CSV format.

Currently evaluated:
- CNN (`cnn1`)
- Transfer Learning (`transfer2`)

## Required input

Each model must provide:

results/<model_name>/test_predictions.csv

<model_name> placeholders are illustrative folder names, not commands to type literally.

Required CSV columns:
- path: image identifier
- true: ground-truth class
- predicted: predicted class

Supported classes:
- glioma
- meningioma
- notumor
- pituitary

All models must use the same test images for paired comparisons.

## Evaluation components

### metrics.py
Computes accuracy, precision, recall, F1-score,
support and confusion matrices.

### plots.py
Generates confusion matrices and model comparison charts.

### statistical_tests.py
Performs the exact McNemar test on paired predictions.

### compare_results.py
Loads model predictions, calculates metrics,
generates visualizations and performs pairwise comparisons.

### error_analysis.py
Identifies:
- Images correctly classified by both models
- Images correctly classified by only one model
- Images misclassified by both models
- Errors grouped by true class

## Running the evaluation

From the repository root:

    python3 -m evaluation.compare_results

    python3 -m evaluation.error_analysis

## Outputs

Results are saved in:

    results/comparison/

Main outputs:
- model_metrics.csv
- model_comparison.png
- statistical_comparison.csv
- <model>_confusion_matrix.png
- <model>_per_class.csv
- <model_a>_vs_<model_b>_image_errors.csv
- <model_a>_vs_<model_b>_error_summary.csv
- <model_a>_vs_<model_b>_errors_by_class.csv

## Statistical interpretation

McNemar's test compares paired classification correctness.

A p-value below 0.05 indicates evidence of a difference
in the models' error probabilities.

The test does not measure the clinical significance
of a classification error.

## Reusability

To evaluate an additional model:

1. Generate predictions on the same test dataset.
2. Save them in the required CSV format.
3. Place the CSV in results/<model_name>/.
4. Run the evaluation scripts again.

No changes to the evaluation functions are required.
