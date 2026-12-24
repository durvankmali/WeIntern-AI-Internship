# Basic Neural Network from Scratch

[← Week 01](../README.md) | [Main Repository](../../README.md)

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-orange)
![Status](https://img.shields.io/badge/Status-Not%20Started-lightgrey)

## Overview

This project aims to implement a feedforward neural network
from scratch for handwritten digit classification using NumPy.

The primary objective is to understand the mathematical
operations and learning mechanisms underlying neural networks.

## Problem Statement

Classify grayscale images of handwritten digits into one of
ten categories, ranging from 0 to 9.

## Objectives

- Implement a neural network without ML frameworks.
- Understand forward and backward propagation.
- Implement activation and loss functions.
- Train the network using gradient descent.
- Evaluate model performance.
- Visualize predictions and training progress.

## Dataset

**Planned Dataset:** MNIST Handwritten Digits

| Property | Details |
|---|---|
| Total Images | 70,000 |
| Original Training Set | 60,000 |
| Original Test Set | 10,000 |
| Image Dimensions | 28 × 28 |
| Input Features | 784 |
| Classes | 10 |
| Image Type | Grayscale |

## Proposed Model Architecture

| Layer | Neurons | Activation |
|---|---:|---|
| Input | 784 | — |
| Hidden | 128 | ReLU |
| Output | 10 | Softmax |

| Parameter | Proposed Method |
|---|---|
| Loss Function | Categorical Cross-Entropy |
| Optimization | Mini-Batch Gradient Descent |
| Evaluation | Accuracy and Loss |

## Technology Stack

- Python
- NumPy
- Matplotlib
- Jupyter Notebook

## Project Structure

```text
Task-01-Neural-Network/
├── data/
├── notebooks/
├── src/
├── outputs/
├── tests/
├── reports/
├── README.md
└── requirements.txt
```

## Implementation Progress

- [ ] Dataset acquisition
- [ ] Exploratory visualization
- [ ] Data preprocessing
- [ ] Weight initialization
- [ ] Activation functions
- [ ] Forward propagation
- [ ] Loss calculation
- [ ] Backpropagation
- [ ] Gradient descent
- [ ] Model training
- [ ] Model evaluation
- [ ] Result visualization
- [ ] Testing and documentation

## Evaluation Metrics

| Metric | Result |
|---|---|
| Training Accuracy | Pending |
| Validation Accuracy | Pending |
| Test Accuracy | Pending |
| Training Loss | Pending |
| Validation Loss | Pending |

## Expected Visualizations

- Sample handwritten digits
- Training and validation loss curves
- Training and validation accuracy curves
- Actual vs predicted labels
- Confusion matrix
- Misclassified samples

## Project Resources

- [Notebooks](./notebooks/)
- [Source Code](./src/)
- [Outputs](./outputs/)
- [Tests](./tests/)
- [Project Report](./reports/)

## Author

**Durvank Mali**  
Artificial Intelligence Intern — WeIntern

---

[← Week 01](../README.md) | [Main Repository](../../README.md)