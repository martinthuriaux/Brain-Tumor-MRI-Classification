"""
Shows what each step of our training transform does to an image.

For every step of train_transform (in cnn/data_preprocessing.py), it draws two rows:
    top:    the image after that step
    bottom: the histogram of the pixel values (how many pixels have each brightness)

It does this for one notumor MRI, one glioma MRI and, if SHOW_SAMPLE_PHOTO is True, for a classic
colour photo (the "coffee" test image that comes with scikit-image), where the effect of each step
is easier to see than on a dark MRI.

The random steps normally only happen some of the time (for example p=0.3). Here every step is forced
to happen, so that you can see what each one does.

Run from the repo root:
    python data_visualisation/show_transforms.py
The figures are saved to figures/transform_steps_<name>.png
"""
import copy
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import NullFormatter
from PIL import Image
from torchvision import transforms

# data_preprocessing.py lives in cnn/, so we add that folder to the folders Python searches for imports
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cnn"))
from data_preprocessing import DATA_DIR, train_transform  # noqa: E402

# one example MRI from each of these classes: a bright notumor image next to a tumor image
CLASSES_TO_SHOW = ["notumor", "glioma"]

# also show the steps on a colour photo (needs scikit-image: pip install scikit-image)
SHOW_SAMPLE_PHOTO = True

# fixes the random rotation, shift and blur, so the figures are the same every time
torch.manual_seed(0)


def step_name(step):
    """Short name of a step, e.g. 'RandomAffine'. RandomApply is named after the step inside it,
    and Lambda after the function it runs."""
    if isinstance(step, transforms.RandomApply):
        return type(step.transforms[0]).__name__
    if isinstance(step, transforms.Lambda):
        return step.lambd.__name__
    return type(step).__name__


def is_colour(img):
    """True for a PIL image whose red, green and blue channels differ.
    (The MRIs are stored as RGB too, but with three identical channels, so they count as gray.)"""
    if isinstance(img, torch.Tensor) or img.mode != "RGB":
        return False
    rgb = np.asarray(img)
    return not (np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 1], rgb[..., 2]))


def pixel_values(img):
    """The pixel values as a numpy array of decimals: height x width, or height x width x 3 for a colour image."""
    if isinstance(img, torch.Tensor):
        return img[0].numpy().astype(float)
    if is_colour(img):
        return np.asarray(img).astype(float)
    return np.asarray(img.convert("L")).astype(float)


def show_steps(img, title, file_name):
    """Apply train_transform to img one step at a time, draw the result of every step and save the figure."""
    # The value that means black and the value that means white. They start at 0 and 255; ToTensor
    # divides by 255 and Normalize shifts and rescales the values, so black and white move with them.
    # We keep track of them so every image is drawn with the same black and white.
    black, white = 0.0, 255.0

    # apply the steps one by one and keep the result of each step
    images, names, scales = [img], ["original"], [(black, white)]
    for step in train_transform.transforms:
        step = copy.deepcopy(step)   # work on a copy, so the real train_transform is not changed
        if hasattr(step, "p"):
            step.p = 1.0             # force the random steps to happen
        before = img
        img = step(img)
        if isinstance(step, transforms.ToTensor):
            black, white = 0.0, 1.0
        if isinstance(step, transforms.Normalize):
            mean, std = step.mean[0], step.std[0]
            black, white = (black - mean) / std, (white - mean) / std
        if isinstance(step, transforms.Lambda):
            # a per-image standardization, (x - mean) / std with the mean and std of this image
            mean, std = before.mean().item(), before.std().item() + 1e-6
            black, white = (black - mean) / std, (white - mean) / std
        images.append(img)
        names.append(step_name(step))
        scales.append((black, white))

    fig, axes = plt.subplots(2, len(images), figsize=(2.0 * len(images), 4.8))
    for i in range(len(images)):
        values = pixel_values(images[i])
        black, white = scales[i]

        # top row: the image (in colour if it has colours)
        top = axes[0, i]
        if values.ndim == 3:
            top.imshow(values / 255)
        else:
            top.imshow(values, cmap="gray", vmin=black, vmax=white)
        top.set_title(f"{i}. {names[i]}\n{values.shape[1]} x {values.shape[0]} pixels\n"
                      f"values {values.min():.2f} to {values.max():.2f}\n"
                      f"mean {values.mean():.2f}, std {values.std():.2f}", fontsize=7)
        top.axis("off")

        # bottom row: the histogram of the pixel values (one per colour for a colour image)
        bottom = axes[1, i]
        if values.ndim == 3:
            for channel, colour in enumerate(["red", "green", "blue"]):
                bottom.hist(values[..., channel].ravel(), bins=50, color=colour, alpha=0.4)
        else:
            bottom.hist(values.ravel(), bins=50, color="#2a78d6")
        bottom.set_yscale("log")                             # the black background is a huge peak; log scale keeps the rest visible
        bottom.yaxis.set_minor_formatter(NullFormatter())    # no labels on the small in-between ticks
        bottom.set_xlabel("pixel value", fontsize=7)
        bottom.tick_params(labelsize=6)
    axes[1, 0].set_ylabel("number of pixels (log scale)", fontsize=7)

    fig.suptitle(f"Each step of train_transform applied to {title}", fontsize=10)
    fig.tight_layout()
    out_path = ROOT / "figures" / f"transform_steps_{file_name}.png"
    fig.savefig(out_path, dpi=150)
    print(f"saved {out_path.relative_to(ROOT)}")


def load_mri(class_name):
    """The first training image of a class, opened the same way ImageFolder opens it (as RGB)."""
    path = sorted((DATA_DIR / "Training" / class_name).iterdir())[0]
    return Image.open(path).convert("RGB"), f"{path.name} ({class_name})"


def load_sample_photo():
    """The 'coffee' test photo that comes with scikit-image (no download needed), or None if it isn't installed."""
    try:
        from skimage import data
    except ImportError:
        print("scikit-image is not installed, so the colour photo is skipped (pip install scikit-image)")
        return None
    return Image.fromarray(data.coffee())


if __name__ == "__main__":
    for class_name in CLASSES_TO_SHOW:
        img, title = load_mri(class_name)
        show_steps(img, title, class_name)

    if SHOW_SAMPLE_PHOTO:
        photo = load_sample_photo()
        if photo is not None:
            show_steps(photo, "a colour photo (coffee, from scikit-image)", "sample_photo")

    plt.show()