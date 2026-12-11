# Brain Tumor MRI Classification

Group project for APM_51658 Python for Data Science (Project 3). We classify brain MRI scans into four classes (glioma, meningioma, pituitary tumour, no tumour) and compare two approaches trained and tested on the same data split:

1. **A small CNN trained from scratch** in PyTorch.
2. **Transfer learning with ResNet18.** The network is pretrained on ImageNet and its layers are frozen. Only a new final layer is trained.


## Results

Results on the held-out test set :

| Model | Trainable parameters | Selected epoch (of 30) | Accuracy | Macro F1 |
|---|---|---|---|---|
| CNN from scratch (`cnn1`) | 1,173,668 | 26 | 91.5% | 0.913 |
| Frozen ResNet18 (`transfer2`) | 2,052 | 27 | 84.4% | 0.840 |

Glioma has the lowest recall for both models. Per-class metrics, confusion matrices, predictions and training curves are in `results/`.

## Repository structure

```
dataset/              MRI images: Training/ and Testing/, one folder per class
cnn/                  CNN trained from scratch
transfer_learning/    frozen ResNet18
data_visualisation/   data exploration and figures for the report
evaluation/           shared helpers for metrics, plots and statistical tests
checkpoints/          saved model weights and per-epoch training histories
results/              test-set metrics and figures for each evaluated run
figures/              figures made by the data_visualisation/ scripts
docs/                 course guidelines and project brief
```

### What each script does

**`cnn/`**

| Script | What it does |
|---|---|
| `data_preprocessing.py` | Defines the image transforms. All images are converted to grayscale, resized to 224×224 and normalised; training images are also augmented (flip, small rotation/shift/zoom, blur, sharpening). Makes the stratified 80/20 train/validation split (seed 42) and returns the DataLoaders. |
| `model.py` | The CNN has four convolutional blocks with 32, 64, 128 and 256 channels. Each block is 2 × (3×3 convolution, batch norm, ReLU) followed by max pooling. Global average pooling, dropout (0.5) and one linear layer give the four class scores. |
| `train.py` | Trains for 30 epochs (Adam, learning rate 0.001, cosine schedule). Saves to `checkpoints/`: the best epoch by validation accuracy, a snapshot every 5 epochs, and a CSV with each epoch's loss and accuracy. |
| `evaluationCNN.py` | Evaluates the latest run's best model on the test set. `--epoch E` evaluates a snapshot instead. Saves metrics, predictions and figures to `results/cnn<N>/`. |

**`transfer_learning/`**

| Script | What it does |
|---|---|
| `transfer_learning_preprocessing.py` | Uses the same split (80/20, seed 42) and the same augmentation as the CNN. Images have 3 channels and ImageNet normalisation, as ResNet18 expects. |
| `transfer_learning.py` | Loads the ImageNet ResNet18, freezes all its layers and replaces the final layer with a 4-class one. Training is the same as `train.py`, and the checkpoint and history files are named `transfer<N>_...`. |
| `evaluationTransfer.py` | Same as `evaluationCNN.py`, for ResNet18. Results go to `results/transfer<N>/`, with the same file names, so the two models can be compared directly. |

**`data_visualisation/`**

| Script | What it does |
|---|---|
| `explore_data.py` | Counts the images per class and split, with their sizes and colour modes. |
| `image_stats.py` | Measures brightness, contrast, background fraction and sharpness per class, and draws each class's average image. |
| `compute_mean_and_stddev.py` | Computes the pixel mean and standard deviation of the training split, used for normalisation. |
| `show_transformations.py` | Shows what each training transform does to an image, with its pixel histogram. |

**`evaluation/`** holds helper functions:
- `metrics.py` computes the classification metrics.
- `plots.py` draws confusion matrices and model comparisons.
- `statistical_tests.py` runs McNemar's test.

See `evaluation/README.md`.

## Requirements

You need Python 3 and the packages in `requirements.txt` (PyTorch, torchvision, scikit-learn, NumPy, pandas, SciPy, Matplotlib, seaborn, Pillow, tqdm):

```
pip install -r requirements.txt
```

Two packages are optional:
- `statsmodels`, for `evaluation/statistical_tests.py`.
- `scikit-image`, for the colour sample photo in `show_transformations.py`.

```
pip install statsmodels scikit-image
```

The scripts use an NVIDIA GPU (CUDA) or an Apple Silicon GPU (MPS) if one is available, and the CPU otherwise. A GPU is recommended for training.

## Usage

Run every command from the repository root:

```
python cnn/train.py
python cnn/evaluationCNN.py
python cnn/evaluationCNN.py --epoch 10
python transfer_learning/transfer_learning.py
python transfer_learning/evaluationTransfer.py
```

Notes on running:
- **No retraining needed:** the trained checkpoints are already in `checkpoints/`, so the evaluation scripts run without training first.
- **Run numbers:** each training run gets the next free run number (`cnn2`, `transfer3`, ...). The evaluation scripts always evaluate the run with the highest number.
- **Training time:** in our runs, 30 epochs took 14.8 min for the CNN and 18.3 min for ResNet18.

## Data

We use the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Masoud Nickparvar, Kaggle). Our copy in `dataset/` has 1,400 training and 400 test images per class.

The training folder is split 80/20 (stratified, seed 42) into 4,480 training and 1,120 validation images. The validation set is used to choose the best epoch. The test set is used only once, for the final evaluation.

## Authors

Martin Thuriaux, Joseph Giraudet, Juan Pablo Perissutti, Alessandro Ginefra
