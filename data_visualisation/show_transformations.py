"""
Shows what each step of our training transform does to an image.

For every step of train_transform (in cnn/data_preprocessing.py), it draws:
    top row:    the image after that step
    bottom row: the histogram of its pixel values (how many pixels have each brightness)

The random steps normally only happen some of the time (for example p=0.3). Here every step is forced
to happen, so that you can see what each one does.

Run from the repo root:
    python data_visualisation/show_transforms.py
The figures are saved to figures/transform_steps_<class>.png
"""
import copy
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

# data_preprocessing.py lives in cnn/, so we add that folder to the folders Python searches for imports
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cnn"))
from data_preprocessing import DATA_DIR, train_transform  # noqa: E402

# one example image from each of these classes: a bright notumor image next to a tumor image
CLASSES_TO_SHOW = ["notumor", "glioma"]

# fixes the random rotation, shift and blur, so the figure is the same every time
torch.manual_seed(0)


def step_name(step):
    """Short name of a step, e.g. 'RandomAffine'. RandomApply is named after the step inside it."""
    if isinstance(step, transforms.RandomApply):
        return type(step.transforms[0]).__name__
    return type(step).__name__


def pixel_values(img):
    """The pixel values as a 2D numpy array, for a PIL image or a tensor (first channel)."""
    if isinstance(img, torch.Tensor):
        return img[0].numpy()
    return np.asarray(img.convert("L"))


def show_steps(class_name):
    # the first image of the class folder, opened the same way ImageFolder opens it (as RGB)
    path = sorted((DATA_DIR / "Training" / class_name).iterdir())[100]
    img = Image.open(path).convert("RGB")

    # apply the steps one by one and keep the result of each step
    images = [img]
    names = ["original"]
    for step in train_transform.transforms:
        step = copy.deepcopy(step)   # work on a copy, so the real train_transform is not changed
        if hasattr(step, "p"):
            step.p = 1.0             # force the random steps to happen
        img = step(img)
        images.append(img)
        names.append(step_name(step))

    fig, axes = plt.subplots(2, len(images), figsize=(2.4 * len(images), 5.2))
    for i in range(len(images)):
        values = pixel_values(images[i])

        # PIL images hold whole numbers from 0 (black) to 255 (white); after ToTensor the values are
        # decimals, so we let the colour scale run from their smallest to their largest value
        if isinstance(images[i], torch.Tensor):
            low, high = values.min(), values.max()
        else:
            low, high = 0, 255

        top = axes[0, i]
        top.imshow(values, cmap="gray", vmin=low, vmax=high)
        top.set_title(f"{i}. {names[i]}\n{values.shape[1]} x {values.shape[0]} pixels\n"
                      f"values {values.min():.2f} to {values.max():.2f}\nmean {values.mean():.2f}", fontsize=8)
        top.axis("off")

        bottom = axes[1, i]
        bottom.hist(values.ravel(), bins=50, color="#2a78d6")
        bottom.set_yscale("log")   # the black background is a huge peak; log scale keeps the rest visible
        bottom.set_xlabel("pixel value", fontsize=8)
        bottom.tick_params(labelsize=7)
    axes[1, 0].set_ylabel("number of pixels (log scale)", fontsize=8)

    fig.suptitle(f"Each step of train_transform applied to {path.name} ({class_name})")
    fig.tight_layout()
    out_path = ROOT / "figures" / f"transform_steps_{class_name}.png"
    fig.savefig(out_path, dpi=120)
    print(f"saved {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    for class_name in CLASSES_TO_SHOW:
        show_steps(class_name)
    plt.show()
