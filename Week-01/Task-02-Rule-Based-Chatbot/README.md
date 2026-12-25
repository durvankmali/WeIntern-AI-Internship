# Rule-Based Chatbot

[← Week 01](../README.md) | [Main Repository](../../README.md)

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-Rule%20Based-green)
![JSON](https://img.shields.io/badge/JSON-Data-orange)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

## Overview

**CampusConnect** is a command-line chatbot for students preparing for campus placements. It answers questions about four topics using keywords and regular expressions. All replies come from local files, so the chatbot works offline.

> The placement drive is fictional. CampusConnect explains sample criteria. It cannot check a student's records or decide whether they qualify.

[Project report (PDF)](./reports/Task-02-Rule-Based-Chatbot-Report.pdf) · [Editable report (Word)](./reports/Task-02-Rule-Based-Chatbot-Report.docx) · [Sample conversations](./outputs/sample_conversations.txt) · [Test results](./outputs/test_results.txt)

## Installation and Usage

The project was tested with Python 3.12.10 on Windows. The chatbot and tests use only the Python standard library. No package installation or API key is needed.

From the repository root, run these commands in PowerShell.

```powershell
Set-Location .\Week-01\Task-02-Rule-Based-Chatbot
python -m src.main
```

Type `help` to see the topics. Ask one question at a time. Type `exit`, `quit` or `bye` to end the session.

| Topic | Try asking |
|---|---|
| Placement eligibility | Am I eligible with 7.5 CGPA? |
| Resume preparation | How do I write a CV? |
| Interview preparation | How do I prepare for an HR round? |
| Recruitment process | How many rounds are there? |

## Problem Statement and Objectives

A student might ask “Can I apply for the drive?” without mentioning eligibility. A simple search for “hi” could also mistake “shipping” for a greeting. The goal was to recognize common ways of asking a placement question, avoid partial word matches and give a useful reply when a question is unclear.

## Sample Conversation

These exchanges come from the [second recorded session](./outputs/sample_conversations.txt). The wording can vary between runs.

**You:** Resume and interview

**CampusConnect:** I found more than one topic. Could you ask about one at a time?

**You:** Shipping

**CampusConnect:** I'm not sure about that one. Type help to see the topics I cover.

## How It Works

1. The terminal loads and validates the [intent dataset](./data/intents.json) once at startup. A blank line prompts the user to enter a message.
2. The preprocessing function converts text to lowercase, separates words and preserves decimals such as `7.5`. For example, `HR-round!` becomes `hr round`.
3. The engine checks whole words and regular expressions. Each matching intent counts once, even when several keywords match.
4. A topic takes priority over a greeting. For example, `Hi, CV tips?` selects the resume topic. If two topics remain, the bot asks the user to choose one.
5. For a single match, the engine picks a stored reply at random. If nothing matches, it picks a fallback. A farewell ends the loop after the reply is printed.

### Intent Dataset

The JSON file contains four placement topics and three additional intents for greetings, help and farewells. Each entry has a `tag`, `keywords`, `patterns` and two `responses`. A separate `fallback` list contains two replies for unknown questions.

For example, the `resume` intent recognizes `cv` as a whole word and `curriculum vitae` as a phrase. To change the advice, edit that entry's responses and restart the chatbot.

### Project Structure and Technology Stack

| File | Responsibility |
|---|---|
| [src/main.py](./src/main.py) | Reads terminal input, displays replies and handles exits. |
| [src/preprocessing.py](./src/preprocessing.py) | Uses `re` to clean the message. |
| [src/chatbot.py](./src/chatbot.py) | Loads rules with `pathlib` and `json`, matches intents and selects replies with `random.choice()`. |
| [tests/test_chatbot.py](./tests/test_chatbot.py) | Checks the chatbot with `unittest`, simulated input and temporary files. |
| [requirements.txt](./requirements.txt) | Records that the project has no third-party dependencies. |

## Testing

Run the following command from the Task 02 directory.

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

| Automated test group | Passed |
|---|---:|
| Text preprocessing | 5/5 |
| Intent recognition and responses | 11/11 |
| Dataset validation | 4/4 |
| Terminal behaviour | 2/2 |
| **Total** | **22/22** |

All 12 manual checks also passed. The [test log](./outputs/test_results.txt) records the automated run. The [two sample sessions](./outputs/sample_conversations.txt) contain 13 user inputs and 13 replies.

## Screenshots

### Startup and help

![CampusConnect welcomes the user and lists the four topics](./outputs/screenshots/01_chatbot_startup.png)

### Four placement topics

![Eligibility, resume, interview and recruitment questions with replies](./outputs/screenshots/02_placement_topics.png)

### Unclear questions and exit

![The bot handles overlapping topics, unknown queries, blank input and exit](./outputs/screenshots/03_edge_cases.png)

### Automated tests

![Terminal showing all 22 tests passing](./outputs/screenshots/04_automated_tests.png)

## Limitations and Future Improvements

- Unfamiliar wording can trigger a fallback. More examples from students could guide new phrase rules and tests.
- Each message is processed independently. Remembering the last topic could help with follow-up questions such as “What about the next round?” after a question about the aptitude test.

## Completion Checklist

- [x] Define four placement topics and store the rules in JSON.
- [x] Implement text cleaning, intent matching and response selection.
- [x] Handle greetings, help, unclear questions, fallback replies and exits.
- [x] Run manual and automated tests.
- [x] Save conversations, screenshots and test results.
- [x] Prepare the Word and PDF reports and document how to run the project.

## Author

**Durvank Mali**<br>
Artificial Intelligence Intern — WeIntern

---

[← Week 01](../README.md) | [Main Repository](../../README.md)
