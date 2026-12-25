[Task 01](../README.md) / [Notebook](../notebooks/01_neural_network_from_scratch.ipynb) / [Dataset loader](../src/mnist_loader.py)

# MNIST handwritten digits

Each MNIST example pairs a 28 × 28 grayscale image with a digit from 0 to 9. The project uses the original files hosted by the [Computer Vision Data Foundation (CVDF)](https://github.com/cvdfoundation/mnist). The four compressed files stay local and are excluded from Git.

## Download and verify

Run the [notebook](../notebooks/01_neural_network_from_scratch.ipynb) to download the files automatically. To check the data without training the network, run the following in PowerShell from `Week-01/Task-01-Neural-Network/` with the project environment active and dependencies installed.

```powershell
@'
from pathlib import Path
from src.mnist_loader import download_mnist, load_mnist

data_dir = Path("data")
download_mnist(data_dir)
images, labels, test_images, test_labels = load_mnist(data_dir)

print("Training:", images.shape, labels.shape)
print("Test:", test_images.shape, test_labels.shape)
'@ | python
```

After the file checks, the original dataset shapes should be

```text
Training: (60000, 28, 28) (60000,)
Test: (10000, 28, 28) (10000,)
```

The loader checks each compressed file against its expected MD5 checksum. It reuses valid files and downloads missing or damaged ones. It reads the IDX headers and pixel data directly from gzip, so leave the files compressed.

## Local files

If the automatic download fails, save the four files below in this directory with their original names, then rerun the check. The image and label at the same index form one example.

| File | Contents | Raw shape |
| --- | --- | --- |
| [train-images-idx3-ubyte.gz](https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz) | Training images | `(60000, 28, 28)` |
| [train-labels-idx1-ubyte.gz](https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz) | Training labels | `(60000,)` |
| [t10k-images-idx3-ubyte.gz](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz) | Test images | `(10000, 28, 28)` |
| [t10k-labels-idx1-ubyte.gz](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz) | Test labels | `(10000,)` |

## How the project uses the data

The [preprocessing module](../src/preprocessing.py) shuffles the original 60,000 training indices with NumPy's `default_rng(42)`. The first 10,000 indices form the validation set. The remaining 50,000 form the training set. Images and labels use the same indices.

| Split | Images | Purpose |
| --- | ---: | --- |
| Training | 50,000 | Update weights and biases |
| Validation | 10,000 | Select the epoch with the lowest validation loss |
| Test | 10,000 | Evaluate the selected model on the original test set |

Each image becomes a row of 784 features. Converting the pixels from `uint8` to `float32` and dividing by 255 scales them to the interval [0, 1]. Cross-entropy uses ten-column one-hot targets. Accuracy and the confusion matrix use integer labels.

The split is recreated in memory on each run. No separate validation download or preprocessed dataset is needed.
