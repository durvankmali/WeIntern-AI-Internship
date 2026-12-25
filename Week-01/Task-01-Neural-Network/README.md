# Basic Neural Network from Scratch

[← Week 01](../README.md) | [Main Repository](../../README.md)

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-orange)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

## Overview

A feedforward neural network built with NumPy classified **9,662 of 10,000 unseen MNIST images correctly**, achieving **96.62% test accuracy**. The implementation covers weight initialization, forward propagation, backpropagation and gradient descent without machine learning frameworks or automatic differentiation.

[Open the executed notebook](./notebooks/01_neural_network_from_scratch.ipynb) | [View the network implementation](./src/neural_network.py) | [Explore the results](#evaluation-metrics)

## Problem Statement

Given a 28 × 28 grayscale image of a handwritten digit, predict its class from 0 to 9. The goal was to exceed 90% accuracy on the original MNIST test set.

## Objectives

- Trace how a batch of images moves through the network and how the loss changes after an update.
- Verify the manually derived gradients against numerical estimates.
- Select a model using validation loss and examine which digits it confuses on unseen data.

## Dataset

**MNIST Handwritten Digits** contains 70,000 grayscale images. The original 60,000 training examples were shuffled with seed 42 and split into training and validation sets.

| Split | Images | Purpose |
|---|---:|---|
| Training | 50,000 | Update weights and biases |
| Validation | 10,000 | Select the epoch with the lowest loss |
| Test | 10,000 | Evaluate the selected model on the original test set |

Each image becomes a row of 784 features. Converting pixels to `float32` and dividing by 255 scales them to the interval [0, 1]. Cross-entropy uses one-hot targets. Accuracy and the confusion matrix use integer labels.

The [dataset guide](./data/README.md) covers the source files, download instructions and integrity checks.

![One training example for each digit from 0 to 9](./outputs/sample_digits.png)

## Model Architecture

```mermaid
flowchart TD
    A["28 × 28 grayscale image"] --> B["784 normalized pixel values"]
    B --> C["Dense layer · 128 neurons · ReLU"]
    C --> D["Dense layer · 10 scores"]
    D --> E["Softmax probabilities"]
    E --> F["Digit with the highest probability"]
```

| Layer | Neurons | Activation | Trainable parameters |
|---|---:|---|---:|
| Input | 784 | — | 0 |
| Hidden | 128 | ReLU | 100,480 |
| Output | 10 | Softmax | 1,290 |
| **Total** | | | **101,770** |

### Forward and Backward Propagation

For a batch of images $X$, the network computes hidden activations $A_1$ and class probabilities $P$.

$$
A_1 = \mathrm{ReLU}(XW_1+b_1), \qquad P = \mathrm{softmax}(A_1W_2+b_2)
$$

Softmax subtracts the largest score in each row before exponentiation. The loss is calculated directly from the output scores to avoid taking the logarithm of a probability that has rounded to zero.

For one-hot targets $Y$ and batch size $B$, the gradient of mean categorical cross-entropy with respect to the output scores is $(P-Y)/B$. Backpropagation passes this gradient through the output weights and the ReLU mask to calculate the hidden-layer gradients.

### Training Configuration

| Parameter | Value |
|---|---|
| Hidden weight initialization | He normal |
| Output weight initialization | Normal with standard deviation $1/\sqrt{128}$ |
| Bias initialization | Zeros |
| Loss function | Categorical cross-entropy |
| Optimizer | Mini-batch gradient descent |
| Learning rate | 0.1 |
| Batch size | 128 |
| Epochs | 10 |
| Random seed | 42 |
| Parameter updates | 391 per epoch, 3,910 in total |

Each epoch includes the last batch of 80 images. Training and validation metrics are calculated after the final update of each epoch using the same weights.

## Evaluation Metrics

Epoch 10 had the lowest validation loss. The results below correspond to the saved weights from that epoch.

| Split | Accuracy | Cross-entropy loss |
|---|---:|---:|
| Training | 97.22% | 0.101060 |
| Validation | 96.29% | 0.130842 |
| **Test** | **96.62%** | **0.121539** |

The model made **338 errors** on the test set and achieved a **macro F1-score of 0.9658**. Training accuracy exceeded test accuracy by 0.60 percentage points.

[Training history](./outputs/training_history.csv) | [Test metrics](./outputs/test_metrics.csv) | [Per-class metrics](./outputs/per_class_metrics.csv) | [Confusion matrix data](./outputs/confusion_matrix.csv)

## Visualizations and Error Analysis

### Training Progress

Validation loss fell from 0.3346 to 0.1308 over ten epochs. Validation accuracy improved from 90.43% to 96.29%, with smaller gains toward the end of training.

| Cross-entropy loss | Classification accuracy |
|---|---|
| ![Training and validation loss by epoch](./outputs/loss_curve.png) | ![Training and validation accuracy by epoch](./outputs/accuracy_curve.png) |

### Actual vs. Predicted Digits

Each caption shows the actual digit, the prediction and the probability assigned to that prediction.

![Ten test images with their actual and predicted digits](./outputs/predictions.png)

### Confusion Matrix

Rows represent actual digits and columns represent predictions. The diagonal contains the 9,662 correct predictions.

![Counts of actual and predicted digits on the MNIST test set](./outputs/confusion_matrix.png)

Digit **1** had the highest F1-score (0.9846). Digit **9** had the lowest recall (93.76%). Of the 63 missed nines, 21 were classified as fours.

| Actual digit | Predicted digit | Images |
|---:|---:|---:|
| 9 | 4 | 21 |
| 7 | 2 | 13 |
| 5 | 3 | 12 |

These three error patterns account for 46 of the 338 mistakes (13.61%).

### Misclassified Samples

![Examples of incorrectly classified test images with predicted probabilities](./outputs/misclassified_digits.png)

## Technology Stack

- **Python 3.12** for dataset handling, experiment management and automated tests
- **NumPy** for preprocessing, neural network calculations and evaluation metrics
- **Matplotlib** for plots and prediction grids
- **Jupyter Notebook in VS Code** for the executable walkthrough

## Project Structure

| Path | Contents |
|---|---|
| [data/](./data/) | Dataset instructions and locally downloaded MNIST files |
| [notebooks/](./notebooks/) | Executable walkthrough with saved outputs |
| [src/mnist_loader.py](./src/mnist_loader.py) | Download verification and IDX parsing |
| [src/preprocessing.py](./src/preprocessing.py) | Data splitting, flattening, normalization and one-hot encoding |
| [src/neural_network.py](./src/neural_network.py) | Network parameters, activations, loss, gradients and updates |
| [src/training.py](./src/training.py) | Mini-batches, epoch metrics and model selection |
| [src/evaluation.py](./src/evaluation.py) | Test predictions, classification metrics and plots |
| [outputs/](./outputs/) | Six figures and four CSV files |
| [tests/](./tests/) | Automated checks for all five modules |
| [reports/](./reports/) | Final report in PDF and editable Word formats |
| [requirements.txt](./requirements.txt) | NumPy and Matplotlib versions |

## Getting Started

From the repository root, activate the Python environment and run the following in PowerShell.

```powershell
Set-Location .\Week-01\Task-01-Neural-Network
python -m pip install -r requirements.txt
```

### Run the Notebook

1. Open the [project notebook](./notebooks/01_neural_network_from_scratch.ipynb) in VS Code and select the project environment as the Jupyter kernel. If the environment has no kernel, install it with `python -m pip install ipykernel`.
2. Choose **Restart Kernel** and **Run All**. The loader downloads missing MNIST files on the first run. An internet connection is required for the download.
3. Review the selected epoch, test results, error analysis and test output.

Raw datasets and `outputs/model_parameters.npz` are excluded from Git. A fresh clone trains the network because the saved weights are absent. With both weights and history available, the default `RETRAIN = False` reuses the saved run. Set `RETRAIN = True` to replace the local weights, training history and evaluation exports.

The seed fixes the split and random initialization. Small numerical differences across environments can change a few predictions.

### Recreate the Evaluation Outputs

After training, run this command from the task directory to regenerate the figures and evaluation tables from the local weights.

```powershell
python -m src.evaluation
```

## Automated Testing

Run the [test suite](./tests/test_neural_network.py) from the task directory.

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

**All 23 tests passed** for the recorded run. The suite checks IDX parsing, preprocessing, stable probabilities, parameter updates, reproducibility, model selection and exported metric consistency. The CSV consistency check skips when no saved test metrics are available.

The gradient check compares all 26 analytical gradients of a smaller 3–4–2 network with central differences using double precision. This exercises the same backpropagation code as the full model.

## Limitations and Future Work

The evaluation covers centered grayscale MNIST images. Performance on photographs, off-center digits and handwriting from other sources remains unmeasured. A useful next experiment would measure how small shifts affect validation accuracy and investigate whether translation augmentation reduces errors on handwritten nines.

## Completed Work

- [x] Dataset acquisition and exploratory visualization
- [x] Data preprocessing and reproducible validation split
- [x] Weight initialization and activation functions
- [x] Forward propagation and loss calculation
- [x] Backpropagation and gradient descent
- [x] Model training and evaluation
- [x] Result visualization and error analysis
- [x] Automated testing and numerical gradient verification
- [x] Executable notebook and dataset documentation
- [x] Final project report

## Project Resources

- [Notebooks](./notebooks/)
- [Source Code](./src/)
- [Outputs](./outputs/)
- [Tests](./tests/)
- [Project Report (PDF)](./reports/Task-01-Neural-Network-Report.pdf)
- [Editable Project Report (Word)](./reports/Task-01-Neural-Network-Report.docx)

## Author

**Durvank Mali**  
Artificial Intelligence Intern — WeIntern

---

[← Week 01](../README.md) | [Main Repository](../../README.md)
