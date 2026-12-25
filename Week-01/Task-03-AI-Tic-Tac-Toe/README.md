# AI-Based Tic-Tac-Toe

[← Week 01](../README.md) | [Main Repository](../../README.md)

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![Algorithm](https://img.shields.io/badge/Algorithm-Minimax-purple)
![GUI](https://img.shields.io/badge/GUI-Tkinter-green)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

## Overview

Play as **X** against a Python opponent that uses full-depth Minimax. The computer plays **O**, searches the remaining moves and chooses the best outcome it can guarantee. The game runs locally with Tkinter.

**32 tests passed.** With X moving first, the verifier explored **569 complete games** against the implemented AI strategy. O won 386, drew 183 and lost none.

[PDF report](./reports/Task-03-AI-Tic-Tac-Toe-Report.pdf) · [Word report](./reports/Task-03-AI-Tic-Tac-Toe-Report.docx) · [Test results](./outputs/test_results.txt) · [AI verification](./outputs/ai_verification.txt)

| Opening position | AI victory | Draw |
|:---:|:---:|:---:|
| ![X has two marks in the top row and O blocks at the right](./outputs/screenshots/02_gameplay.PNG) | ![O wins on the diagonal from top right to bottom left](./outputs/screenshots/03_ai_victory.PNG) | ![Full board with no winning line](./outputs/screenshots/04_draw.PNG) |

## Problem Statement

How can the computer avoid a loss even when a human sets up two winning threats at once? Checking only the next move can miss a fork. This project explores the consequences of each legal choice until the game ends.

## Objectives

- Implement the board rules and a recursive Minimax search in Python.
- Build a playable interface that tracks wins, losses and draws across rounds.
- Verify the computer’s decisions against every legal sequence of human replies.

## Installation and Execution

The project was tested on Windows with Python 3.12.10. It uses the Python standard library and requires a desktop session with Tkinter and Tcl/Tk support. There are no third-party packages to install. See [requirements.txt](./requirements.txt).

From the repository root, open PowerShell and run the following commands.

```powershell
Set-Location .\Week-01\Task-03-AI-Tic-Tac-Toe
python -m tkinter
```

Close the Tkinter demonstration window, then launch the game from the same directory.

```powershell
python -m src.main
```

If the demonstration window fails to open, check that the selected Python installation includes Tcl/Tk.

## How to Play

1. Select an empty cell to place **X**. You move first.
2. Wait for **O** to respond. The board ignores clicks during the computer’s turn.
3. Complete a row, column or diagonal to win. A full board without a winner is a draw.

The game highlights a winning line, locks the board and updates the score once per completed round.

| Control | Effect |
|---|---|
| **New Game** | Clears the board and keeps the current scores. |
| **Reset Score** | Clears all three counters and starts a fresh round. |

Both controls cancel a pending AI move. Scores last until you reset them or close the window.

[View the starting screen](./outputs/screenshots/01_game_startup.PNG) · [View the scoreboard after three rounds](./outputs/screenshots/05_scoreboard.PNG)

## Architecture and Project Structure

The interface calls the rules and search modules. Both can run independently of Tkinter, so the tests and verifier run without opening a game window.

| File or directory | Responsibility |
|---|---|
| [src/main.py](./src/main.py) | Starts the application and Tkinter event loop. |
| [src/gui.py](./src/gui.py) | Handles clicks, schedules the AI turn and updates the board and scores. |
| [src/game_logic.py](./src/game_logic.py) | Validates moves and detects wins, draws and winning lines. |
| [src/minimax.py](./src/minimax.py) | Evaluates possible continuations and selects O’s move. |
| [tests/test_game_logic.py](./tests/test_game_logic.py) | Tests board rules and completed games. |
| [tests/test_minimax.py](./tests/test_minimax.py) | Tests tactical decisions, scores and board restoration. |
| [verify_ai.py](./verify_ai.py) | Explores every legal human continuation against the actual AI. |
| [outputs/](./outputs/) | Contains the test logs, verification summary and five screenshots. |
| [reports/](./reports/) | Contains the editable Word report and final PDF. |

## Board Representation

A nine-element Python list stores the board in row order. Each cell holds `"X"`, `"O"` or `""` for an empty cell. Indices start at 0 in the top-left corner and end at 8 in the bottom-right corner.

| Row | Left | Centre | Right |
|---|:---:|:---:|:---:|
| Top | 0 | 1 | 2 |
| Middle | 3 | 4 | 5 |
| Bottom | 6 | 7 | 8 |

**Try a short game.** Click 0, 1 and 3, waiting for O after each click. The AI replies at 4, 2 and 6, completing the diagonal through cells 2, 4 and 6.

## Minimax Algorithm

The search tries a move, evaluates the opponent’s replies recursively and undoes the move before trying the next one. O maximizes the score and X minimizes it. The first simulated move has depth 1.

| Outcome | Score for O |
|---|---:|
| O wins | `10 - depth` |
| Draw | `0` |
| X wins | `depth - 10` |

This scoring favours faster wins and delays unavoidable losses. When moves have equal scores, the computer keeps the lowest available index.

### Game-tree example

In this position, O must choose between cells 2 and 6.

```python
board = ["X", "O", "", "X", "O", "X", "", "X", "O"]
```

```mermaid
flowchart TD
    A["O to move"] --> B["O plays 2"]
    A --> C["O plays 6"]
    B --> D["X plays 6 and wins"]
    C --> E["X plays 2 and draws"]
    D --> F["Score −8"]
    E --> G["Score 0"]
```

Playing 2 leaves the first column open. Playing 6 blocks it and guarantees a draw. Since 0 is greater than −8, the computer chooses **6**.

## Testing and Verification

Run both commands from the Task 03 directory.

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
python verify_ai.py
```

### Automated tests

| Suite | Coverage | Passed |
|---|---|---:|
| Game logic | Turn order, invalid inputs, all eight winning lines, draws and game-over checks | 16/16 |
| Minimax | Wins, blocks, forks, opening replies, scoring and board restoration | 16/16 |
| **Total** | **Python unittest** | **32/32** |

### Exhaustive AI verification

The verifier starts with an empty board. At each X turn, it tries every legal move. At each O turn, it calls the same `find_best_move()` function used by the game. It checks that the selected cell is legal and that the search leaves the board unchanged. It independently checks rows, columns and diagonals to determine the outcome.

| Measure | Result |
|---|---:|
| Unique board positions | 776 |
| Completed game sequences | 569 |
| AI wins | 386 |
| Draws | 183 |
| Human wins | 0 |

Unique positions include intermediate boards. Different move orders can reach the same board and still count as separate game sequences.

**Scope of the result.** No legal human sequence defeated this deterministic strategy with X starting first. The counts describe the explored game tree. They do not estimate how often a particular human player will win or draw.

## Limitations and Future Improvements

The game uses a fixed 3 × 3 board, the human always starts and scores are kept only for the current session. Possible extensions include alpha-beta pruning, a choice of starting player and saved scores. An AI-first mode would need its own verification run.

## Completion Checklist

- [x] Board rules, legal moves and outcome detection
- [x] Full-depth Minimax with backtracking
- [x] Tkinter gameplay, winning highlights and scoreboard controls
- [x] Automated tests and exhaustive verification for X starting first
- [x] Gameplay screenshots, execution logs and project reports

## Author

**Durvank Mali**<br>
Artificial Intelligence Intern — WeIntern

---

[← Week 01](../README.md) | [Main Repository](../../README.md)
