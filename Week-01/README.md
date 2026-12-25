# Week 01 — Foundations of Artificial Intelligence

[← Back to Main Repository](../README.md)

![Week](https://img.shields.io/badge/Week-01-blue?style=flat-square)
![Tasks](https://img.shields.io/badge/Tasks-3-purple?style=flat-square)
![Progress](https://img.shields.io/badge/Completed-3%2F3-brightgreen?style=flat-square)

## Overview

Week 1 introduces three fundamental approaches to artificial
intelligence through practical Python implementations.

- Learning from data using neural networks.
- Processing natural language using predefined rules.
- Making optimal decisions using adversarial search.

## Project Dashboard

**3/3 projects completed (100%)** · **77 automated tests passed** across the three projects.

| Task | Project | AI Approach | Status |
|:---:|---|---|---|
| 01 | [Neural Network from Scratch](./Task-01-Neural-Network/) | Machine Learning | 🟢 Completed |
| 02 | [CampusConnect — Rule-Based Chatbot](./Task-02-Rule-Based-Chatbot/) | Rule-Based AI | 🟢 Completed |
| 03 | [AI-Based Tic-Tac-Toe](./Task-03-AI-Tic-Tac-Toe/) | Adversarial Search | 🟢 Completed |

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

Build a 3 × 3 game in which the human plays X and the computer uses Minimax to choose each reply. The Tkinter interface highlights winning cells and tracks scores across rounds.

### Key Concepts

- Board representation and legal move validation
- Recursive game-tree search and backtracking
- Maximizing and minimizing players
- Depth-sensitive scoring and deterministic tie-breaking
- Turn management and scoreboard updates
- Exhaustive verification of the computer’s strategy

**Technologies:** Python 3.12, Tkinter, unittest

### Results

All **32 automated tests** passed. With X starting first, the verifier tried every legal human continuation against the computer’s fixed strategy. It visited **776 distinct board positions** and found **no human wins** in 569 completed game sequences.

| Completed Games | AI Wins | Draws | Human Wins |
|---:|---:|---:|---:|
| 569 | 386 | 183 | 0 |

[View Project →](./Task-03-AI-Tic-Tac-Toe/) | [Screenshots](./Task-03-AI-Tic-Tac-Toe/outputs/screenshots/) | [Test Results](./Task-03-AI-Tic-Tac-Toe/outputs/test_results.txt) | [AI Verification](./Task-03-AI-Tic-Tac-Toe/outputs/ai_verification.txt) | [PDF Report](./Task-03-AI-Tic-Tac-Toe/reports/Task-03-AI-Tic-Tac-Toe-Report.pdf) | [Word Report](./Task-03-AI-Tic-Tac-Toe/reports/Task-03-AI-Tic-Tac-Toe-Report.docx)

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

- [x] Game logic
- [x] Minimax implementation
- [x] GUI development
- [x] Score tracking
- [x] Automated testing and exhaustive AI verification
- [x] Documentation
- [x] Project report

## Weekly Learning Outcomes

This week I learned how to evaluate each AI approach using a different kind of evidence. I measured the neural network’s accuracy on unseen digits, checked the chatbot’s responses to clear and ambiguous questions, and tested whether any legal sequence of human moves could defeat the Tic-Tac-Toe opponent.

---

[← Back to Main Repository](../README.md)
