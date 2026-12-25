# Artificial Intelligence Internship | WeIntern

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Git](https://img.shields.io/badge/Git-F05032?style=for-the-badge&logo=git&logoColor=white)
![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)

![Status](https://img.shields.io/badge/Internship-In%20Progress-blue?style=flat-square)
![Duration](https://img.shields.io/badge/Duration-3%20Months-orange?style=flat-square)

## Overview

This repository documents my three-month Artificial Intelligence
internship at WeIntern. It contains practical implementations,
experiments, technical documentation and project reports organized
by weekly assignments.

The internship focuses on developing practical programming skills
and understanding the underlying principles of artificial
intelligence through hands-on implementation.

## Internship Details

| Information | Details |
|---|---|
| Intern | Durvank Mali |
| Organization | WeIntern Pvt Ltd |
| Domain | Artificial Intelligence |
| Duration | 3 Months |
| Academic Background | MCA – Data Science |
| Primary Language | Python |
| Development Environment | Visual Studio Code |
| Status | In Progress |

## Weekly Progress

| Week | Topic | Tasks | Completed | Status |
|---|---|:---:|:---:|---|
| [Week 01](./Week-01/) | Foundations of Artificial Intelligence | 3 | 3/3 (100%) | 🟢 Completed |

All **77 automated tests** passed across the three Week 01 projects.

## Project Index

### Week 01 — Foundations of Artificial Intelligence

| Task | Project | Core Concepts | Status |
|:---:|---|---|---|
| 01 | [Neural Network from Scratch](./Week-01/Task-01-Neural-Network/) | Deep Learning, Backpropagation, Gradient Descent | 🟢 Completed |
| 02 | [CampusConnect — Rule-Based Chatbot](./Week-01/Task-02-Rule-Based-Chatbot/) | NLP, Regex, Intent Recognition | 🟢 Completed |
| 03 | [AI-Based Tic-Tac-Toe](./Week-01/Task-03-AI-Tic-Tac-Toe/) | Minimax, Recursion, Game Trees | 🟢 Completed |

**Task 01 results:** 96.62% MNIST test accuracy · 23 automated tests passed · [Project report](./Week-01/Task-01-Neural-Network/reports/Task-01-Neural-Network-Report.pdf)

**Task 02 results:** 4 placement topics · 12 manual checks passed · [22 automated tests passed](./Week-01/Task-02-Rule-Based-Chatbot/outputs/test_results.txt) · [Sample conversations](./Week-01/Task-02-Rule-Based-Chatbot/outputs/sample_conversations.txt) · [Project report](./Week-01/Task-02-Rule-Based-Chatbot/reports/Task-02-Rule-Based-Chatbot-Report.pdf)

**Task 03 results:** [32 automated tests passed](./Week-01/Task-03-AI-Tic-Tac-Toe/outputs/test_results.txt) · [AI verification](./Week-01/Task-03-AI-Tic-Tac-Toe/outputs/ai_verification.txt) · [Gameplay screenshots](./Week-01/Task-03-AI-Tic-Tac-Toe/outputs/screenshots/) · [Project report](./Week-01/Task-03-AI-Tic-Tac-Toe/reports/Task-03-AI-Tic-Tac-Toe-Report.pdf)

With the human playing X first, the verifier explored all 569 possible game sequences against the implemented Minimax strategy. The AI won 386 games, drew 183 and lost none.

## Technical Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Numerical Computing | NumPy |
| Data Visualization | Matplotlib |
| Natural Language Processing | Regex, Text Preprocessing, Keyword Mapping |
| Artificial Intelligence | Neural Networks, Rule-Based AI, Minimax |
| Data Storage and Testing | JSON, unittest |
| GUI Development | Tkinter |
| Development Tools | VS Code, Jupyter Notebook |
| Version Control | Git, GitHub |

## Repository Structure

```text
WeIntern-AI-Internship/
├── Week-01/
│   ├── Task-01-Neural-Network/
│   ├── Task-02-Rule-Based-Chatbot/
│   ├── Task-03-AI-Tic-Tac-Toe/
│   └── README.md
├── .gitignore
└── README.md
```

Each project maintains its own source code, documentation,
dependencies, testing files and project reports.

## Learning Objectives

- Understand fundamental artificial intelligence algorithms.
- Implement neural networks using mathematical foundations.
- Explore rule-based natural language processing.
- Develop intelligent decision-making systems.
- Improve Python programming and problem-solving skills.
- Practice modular programming and software testing.
- Maintain reproducible development environments.
- Follow structured Git and GitHub workflows.
- Develop technical documentation and reporting skills.

## Getting Started

### Prerequisites

- Python 3.12
- Git
- Visual Studio Code
- Python and Jupyter extensions

### 1. Clone the repository

```bash
git clone https://github.com/durvankmali/WeIntern-AI-Internship.git
```

### 2. Navigate to the repository

```bash
cd WeIntern-AI-Internship
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 5. Install project dependencies

Navigate to the required project directory and run:

```bash
python -m pip install -r requirements.txt
```

Each project README explains how to run the code, prepare any required data and check the results. Tasks 02 and 03 use only the Python standard library.

### Run AI-Based Tic-Tac-Toe

From the repository root, run these commands in PowerShell with a Python installation that includes Tkinter.

```powershell
Set-Location .\Week-01\Task-03-AI-Tic-Tac-Toe
python -m src.main
```

Close the game window, then run the tests and verify the AI strategy from the same directory.

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
python verify_ai.py
```

## Documentation

Each completed project includes the following materials.

- Problem statement and objectives
- Technical implementation
- Algorithm explanation
- Source code
- Testing and evaluation
- Output visualizations or screenshots
- Project report
- Key learnings and limitations

## Progress Legend

| Status | Description |
|---|---|
| ⚪ Not Started | Implementation pending |
| 🟡 In Progress | Development underway |
| 🔵 Testing | Implementation under verification |
| 🟢 Completed | Implementation, testing and documentation complete |

## Author

**Durvank Mali**

MCA — Data Science<br>
Artificial Intelligence Intern at WeIntern

[![GitHub](https://img.shields.io/badge/GitHub-durvankmali-181717?style=flat-square&logo=github)](https://github.com/durvankmali)

---

This repository is maintained for internship learning,
implementation and evaluation purposes.
