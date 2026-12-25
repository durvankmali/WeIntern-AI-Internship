"""Prepare raw MNIST images and labels for the NumPy digit classifier."""

import numpy as np


def split_train_validation(
    images: np.ndarray,
    labels: np.ndarray,
    validation_size: int = 10_000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split the original training set into X_train, y_train, X_val, y_val."""
    if labels.ndim != 1 or images.ndim < 2 or len(images) != len(labels):
        raise ValueError("Each image needs one label in a 1D array.")

    n = len(labels)
    if isinstance(validation_size, bool) or not isinstance(validation_size, (int, np.integer)):
        raise TypeError("validation_size must be an integer number of images.")
    if not 0 < validation_size < n:
        raise ValueError("Both the training and validation sets need at least one image.")

    # Shuffle the row numbers once so each image stays with its label.
    indices = np.random.default_rng(seed).permutation(n)
    val_idx = indices[:validation_size]
    train_idx = indices[validation_size:]

    return images[train_idx], labels[train_idx], images[val_idx], labels[val_idx]


def flatten_images(images: np.ndarray) -> np.ndarray:
    """Turn a batch of 28 x 28 images into one row of 784 pixels per image."""
    if images.ndim != 3 or images.shape[1:] != (28, 28):
        raise ValueError(f"Expected shape (N, 28, 28), got {images.shape}.")

    return images.reshape(len(images), 28 * 28)


def normalize_images(images: np.ndarray) -> np.ndarray:
    """Scale raw uint8 pixels to float32 values between 0 and 1."""
    if images.dtype != np.uint8:
        raise TypeError("Expected raw uint8 pixels. Check whether they were already scaled.")

    # The loader's arrays are read-only. Scale a floating-point copy instead.
    scaled = images.astype(np.float32)
    scaled /= 255.0
    return scaled


def one_hot_encode(labels: np.ndarray, num_classes: int = 10) -> np.ndarray:
    """Return one target row per label, with a 1 in the correct class column."""
    if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Expected a 1D array of integer labels.")
    if isinstance(num_classes, bool) or not isinstance(num_classes, (int, np.integer)):
        raise TypeError("num_classes must be an integer.")
    if num_classes < 1:
        raise ValueError("num_classes must be positive.")
    if np.any(labels < 0) or np.any(labels >= num_classes):
        raise ValueError(f"Labels must be between 0 and {num_classes - 1}.")

    # Keep all ten columns even when a batch contains only a few digits.
    targets = np.zeros((len(labels), num_classes), dtype=np.float32)
    targets[np.arange(len(labels)), labels] = 1.0
    return targets


def prepare_images(images: np.ndarray) -> np.ndarray:
    """Apply the same two steps to any raw MNIST image batch."""
    return normalize_images(flatten_images(images))
