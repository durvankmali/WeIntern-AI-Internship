"""Download and read the original MNIST training and test splits."""

import gzip
import hashlib
import struct
import urllib.request
from pathlib import Path

import numpy as np

# Source: https://github.com/cvdfoundation/mnist
MNIST_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"

# These checksums apply to the compressed files, before extraction.
MNIST_FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


def calculate_md5(file_path: Path) -> str:
    """Return the checksum used to detect incomplete or corrupted downloads."""
    with file_path.open("rb") as file:
        return hashlib.file_digest(file, "md5").hexdigest()


def download_mnist(data_dir: Path) -> None:
    """Reuse valid local files and download only what is missing or damaged."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    for filename, expected_md5 in MNIST_FILES.items():
        path = data_dir / filename
        if path.is_file() and calculate_md5(path) == expected_md5:
            print(f"Already verified: {filename}")
            continue

        # An interrupted download should never look like a finished file.
        temp_path = data_dir / f"{filename}.part"
        print(f"Downloading: {filename}")
        try:
            urllib.request.urlretrieve(MNIST_URL + filename, temp_path)
            if calculate_md5(temp_path) != expected_md5:
                raise ValueError(f"Checksum mismatch: {filename}")
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def load_images(file_path: Path) -> np.ndarray:
    """Read one compressed IDX image file as (images, rows, columns)."""
    with gzip.open(file_path, "rb") as file:
        # IDX stores each header field as a four-byte, big-endian integer.
        header = file.read(16)
        if len(header) != 16:
            raise ValueError(f"Incomplete image header in {file_path}")

        magic, count, rows, cols = struct.unpack(">IIII", header)
        if magic != 2051 or (rows, cols) != (28, 28):
            raise ValueError(f"Unexpected MNIST image header in {file_path}")

        pixels = np.frombuffer(file.read(), dtype=np.uint8)
        if pixels.size != count * rows * cols:
            raise ValueError(f"Pixel count disagrees with the header in {file_path}")

    return pixels.reshape(count, rows, cols)


def load_labels(file_path: Path) -> np.ndarray:
    """Read one digit per image, preserving the original order."""
    with gzip.open(file_path, "rb") as file:
        header = file.read(8)
        if len(header) != 8:
            raise ValueError(f"Incomplete label header in {file_path}")

        magic, count = struct.unpack(">II", header)
        if magic != 2049:
            raise ValueError(f"Expected an IDX label file: {file_path}")

        labels = np.frombuffer(file.read(), dtype=np.uint8)
        if labels.size != count:
            raise ValueError(f"Label count disagrees with the header in {file_path}")
        if np.any(labels > 9):
            raise ValueError(f"Found a label outside 0–9 in {file_path}")

    return labels


def load_mnist(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return X_train, y_train, X_test and y_test as raw uint8 arrays."""
    data_dir = Path(data_dir)
    X_train = load_images(data_dir / "train-images-idx3-ubyte.gz")
    y_train = load_labels(data_dir / "train-labels-idx1-ubyte.gz")
    X_test = load_images(data_dir / "t10k-images-idx3-ubyte.gz")
    y_test = load_labels(data_dir / "t10k-labels-idx1-ubyte.gz")

    # Check the original split sizes before we set aside any validation data.
    if len(X_train) != 60_000 or len(y_train) != 60_000:
        raise ValueError("Expected 60,000 training images and labels.")
    if len(X_test) != 10_000 or len(y_test) != 10_000:
        raise ValueError("Expected 10,000 test images and labels.")

    return X_train, y_train, X_test, y_test
