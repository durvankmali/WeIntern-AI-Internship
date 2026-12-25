# Week 01 — Foundations of Artificial Intelligence

[← Back to Main Repository](../README.md)

![Week](https://img.shields.io/badge/Week-01-blue?style=flat-square)
![Tasks](https://img.shields.io/badge/Tasks-3-purple?style=flat-square)
![Progress](https://img.shields.io/badge/Completed-2%2F3-orange?style=flat-square)

## Overview

Week 1 introduces three fundamental approaches to artificial
intelligence through practical Python implementations.

- Learning from data using neural networks.
- Processing natural language using predefined rules.
- Making optimal decisions using adversarial search.

## Project Dashboard

| Task | Project | AI Approach | Status |
|:---:|---|---|---|
| 01 | [Neural Network from Scratch](./Task-01-Neural-Network/) | Machine Learning | 🟢 Completed |
| 02 | [CampusConnect — Rule-Based Chatbot](./Task-02-Rule-Based-Chatbot/) | Rule-Based AI | 🟢 Completed |
| 03 | [AI-Based Tic-Tac-Toe](./Task-03-AI-Tic-Tac-Toe/) | Adversarial Search | ⚪ Not Started |

## Task 01 — Basic Neural Network from Scratch

### Objective

Develop a neural network capable of classifying handwritten
digits using NumPy without machine learning frameworks.

### Key Concepts

- Data preprocessing
- Neural network architecture
- Forward propagation
- Activation functions
- Backpropagation
- Gradient descent
- Loss and accuracy evaluation

**Technologies:** Python, NumPy, Matplotlib

### Results

The network correctly classified **9,662 of 10,000** unseen MNIST images. All 23 automated tests passed, including numerical gradient checks.

| Training Accuracy | Validation Accuracy | Test Accuracy | Macro F1 |
|---:|---:|---:|---:|
| 97.22% | 96.29% | **96.62%** | 0.9658 |

[View Project →](./Task-01-Neural-Network/) | [Notebook](./Task-01-Neural-Network/notebooks/01_neural_network_from_scratch.ipynb) | [PDF Report](./Task-01-Neural-Network/reports/Task-01-Neural-Network-Report.pdf) | [Word Report](./Task-01-Neural-Network/reports/Task-01-Neural-Network-Report.docx)

---

## Task 02 — Rule-Based Chatbot

### Objective

Build **CampusConnect**, a command-line chatbot that answers questions about placement eligibility, resume preparation, interviews and recruitment stages for a fictional campus drive.

### Key Concepts

- Text preprocessing and whole-word matching
- Keyword mapping and regular expressions
- Intent recognition and greeting priority
- Clarification for overlapping topics
- Fallback responses for unknown questions
- JSON data handling

**Technologies:** Python 3.12, regular expressions, JSON, unittest

### Results

CampusConnect recognizes four placement topics plus greetings, help and farewells. For example, “Hi, CV tips?” returns resume advice, while “Resume and interview” prompts the student to choose one topic.

| Placement Topics | Manual Checks Passed | Automated Tests Passed |
|---:|---:|---:|
| 4 | 12/12 | 22/22 |

[View Project →](./Task-02-Rule-Based-Chatbot/) | [Sample Conversations](./Task-02-Rule-Based-Chatbot/outputs/sample_conversations.txt) | [Test Results](./Task-02-Rule-Based-Chatbot/outputs/test_results.txt) | [PDF Report](./Task-02-Rule-Based-Chatbot/reports/Task-02-Rule-Based-Chatbot-Report.pdf) | [Word Report](./Task-02-Rule-Based-Chatbot/reports/Task-02-Rule-Based-Chatbot-Report.docx)

---

## Task 03 — AI-Based Tic-Tac-Toe

### Objective

Develop an intelligent Tic-Tac-Toe opponent capable of
selecting optimal moves using the Minimax algorithm.

### Key Concepts

- Game state representation
- Recursion
- Game trees
- Adversarial search
- Minimax algorithm
- Optimal decision-making
- GUI development

**Technologies:** Python, Tkinter

[View Project →](./Task-03-AI-Tic-Tac-Toe/)

---

## Comparing the AI Approaches

| Feature | Neural Network | Chatbot | Tic-Tac-Toe |
|---|---|---|---|
| Approach | Learning from data | Predefined rules | Game-tree search |
| Training Required | Yes | No | No |
| Primary Input | Digit images | Text | Board state |
| Output | Predicted digit | Text response | Optimal move |
| Evaluation | Loss and accuracy | Response correctness | Game outcomes |

## Completion Checklist

### Task 01

- [x] Dataset preparation
- [x] Neural network implementation
- [x] Training and evaluation
- [x] Visualization
- [x] Testing
- [x] Documentation
- [x] Project report

### Task 02

- [x] Intent dataset preparation
- [x] Text preprocessing
- [x] Pattern matching
- [x] Response generation
- [x] Testing
- [x] Documentation
- [x] Project report

### Task 03

- [ ] Game logic
- [ ] Minimax implementation
- [ ] GUI development
- [ ] Score tracking
- [ ] Testing
- [ ] Documentation
- [ ] Project report

## Weekly Learning Outcomes

By the end of this week, I aim to understand how different
AI approaches solve problems through learning, predefined
rules and search-based decision-making.

---

[← Back to Main Repository](../README.md)
