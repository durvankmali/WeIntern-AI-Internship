"""Evaluate the saved MNIST classifier. Run with python -m src.evaluation."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from .mnist_loader import load_mnist
from .neural_network import accuracy, cross_entropy, forward
from .preprocessing import one_hot_encode, prepare_images, split_train_validation
from .training import evaluate

ROOT = Path(__file__).resolve().parents[1]


def confusion_matrix(actual, predicted, num_classes=10):
    """Rows are true digits. Columns are predicted digits."""
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if actual.ndim != 1 or actual.shape != predicted.shape or not actual.size:
        raise ValueError("Provide two nonempty 1D arrays of equal length.")
    for labels in (actual, predicted):
        if not np.issubdtype(labels.dtype, np.integer):
            raise TypeError("Use integer digit labels.")
        if np.any(labels < 0) or np.any(labels >= num_classes):
            raise ValueError("Digit outside the class range.")

    counts = np.zeros((num_classes, num_classes), dtype=int)
    # Many images land in the same cell. Count every occurrence.
    np.add.at(counts, (actual, predicted), 1)
    return counts


def per_class_metrics(counts):
    """Calculate precision, recall, F1 and support for each digit."""
    def divide(a, b):
        # Report zero for an undefined ratio, e.g. a digit never predicted.
        return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)

    correct = counts.diagonal()
    support = counts.sum(axis=1)
    precision = divide(correct, counts.sum(axis=0))
    recall = divide(correct, support)
    f1 = divide(2 * precision * recall, precision + recall)
    return precision, recall, f1, support


def _save(fig, path):
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_curves(history, output_dir):
    epochs = [int(row["epoch"]) for row in history]
    for metric, label in (("loss", "Cross-entropy loss"), ("accuracy", "Accuracy")):
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        for key, name, color, marker in (
            ("train", "Training", "#2055A5", "o"),
            ("val", "Validation", "#B64B13", "s"),
        ):
            values = [float(row[f"{key}_{metric}"]) for row in history]
            ax.plot(epochs, values, marker=marker, color=color, label=name, lw=2)

        ax.set(xlabel="Epoch", ylabel=label, xticks=epochs)
        ax.set_title(f"Training and validation {metric}", loc="left", weight="bold", pad=12)
        if metric == "accuracy":
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False)
        _save(fig, output_dir / f"{metric}_curve.png")


def plot_confusion_matrix(counts, output_dir):
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    ax.imshow(counts, cmap="Blues", vmin=0)
    ticks = range(len(counts))
    ax.set(xticks=ticks, yticks=ticks, xlabel="Predicted digit", ylabel="Actual digit")
    ax.set_title("MNIST test set   /   Image counts", loc="left", weight="bold", pad=14)
    threshold = counts.max() * 0.55
    for (row, col), count in np.ndenumerate(counts):
        color = "white" if count > threshold else "#172E47"
        ax.text(col, row, str(count), color=color, ha="center", va="center", fontsize=9)
    _save(fig, output_dir / "confusion_matrix.png")


def _image_grid(images, labels, indices, title, path, probs=None):
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.8), layout="constrained")
    fig.suptitle(title, fontsize=14, weight="bold")
    for ax in axes.flat:
        ax.set_axis_off()
    if len(indices) == 0:
        fig.text(0.5, 0.5, "No classification errors.", ha="center")

    for ax, i in zip(axes.flat, indices):
        ax.imshow(images[i], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        if probs is None:
            ax.set_title(f"Digit {labels[i]}", fontsize=11)
        else:
            guess = probs[i].argmax()
            color = "#116553" if guess == labels[i] else "#B13125"
            caption = f"{labels[i]} → {guess}   ({probs[i, guess]:.1%})"
            ax.set_title(caption, color=color, fontsize=10)
    _save(fig, path)


def _write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def run_evaluation(project_root=ROOT, seed=42):
    """Read the local run, check its validation result and export the test analysis."""
    root = Path(project_root)
    out = root / "outputs"
    with np.load(out / "model_parameters.npz", allow_pickle=False) as saved:
        params = {key: saved[key] for key in ("W1", "b1", "W2", "b2")}
    with (out / "training_history.csv").open(newline="", encoding="utf-8") as file:
        history = list(csv.DictReader(file))
    best = min(history, key=lambda row: float(row["val_loss"]))

    images, labels, test_images, y = load_mnist(root / "data")
    train_x, train_y, val_x, val_y = split_train_validation(images, labels, seed=seed)
    val_loss, val_acc = evaluate(prepare_images(val_x), one_hot_encode(val_y), params)
    recorded = [float(best["val_loss"]), float(best["val_accuracy"])]
    if not np.allclose([val_loss, val_acc], recorded, atol=1e-5, rtol=1e-5):
        raise ValueError("Validation mismatch. Check the saved model, history and split seed.")

    # Keep the probabilities from one test pass for both metrics and plots.
    cache = forward(prepare_images(test_images), params)
    probs = cache["probs"]
    loss = cross_entropy(cache["Z2"], one_hot_encode(y))
    acc = accuracy(probs, y)
    predicted = probs.argmax(axis=1)
    counts = confusion_matrix(y, predicted)
    if not np.isfinite(loss) or not np.allclose(probs.sum(axis=1), 1):
        raise ValueError("Invalid test loss or probabilities.")
    if counts.sum() != len(y) or not np.isclose(counts.trace() / len(y), acc):
        raise ValueError("Confusion matrix disagrees with test accuracy.")

    precision, recall, f1, support = per_class_metrics(counts)
    errors = np.flatnonzero(y != predicted)
    summary = {
        "best_epoch": int(best["epoch"]),
        "test_loss": loss,
        "test_accuracy": acc,
        "correct": int(counts.trace()),
        "errors": len(errors),
        "macro_f1": float(f1.mean()),
    }
    _write_csv(out / "test_metrics.csv", summary.keys(), [summary.values()])
    _write_csv(out / "per_class_metrics.csv",
               ["digit", "precision", "recall", "f1", "support"],
               zip(range(10), precision, recall, f1, support))
    _write_csv(out / "confusion_matrix.csv", ["actual/predicted", *range(10)],
               ([i, *row] for i, row in enumerate(counts)))

    plot_curves(history, out)
    plot_confusion_matrix(counts, out)
    samples = [np.flatnonzero(train_y == digit)[0] for digit in range(10)]
    _image_grid(train_x, train_y, samples, "Training examples by digit",
                out / "sample_digits.png")
    rng = np.random.default_rng(seed)
    _image_grid(test_images, y, rng.choice(len(y), 10, replace=False),
                "Test examples   /   Actual → predicted (model probability)",
                out / "predictions.png", probs)
    _image_grid(test_images, y, rng.permutation(errors)[:10],
                "Misclassified examples   /   Actual → predicted (model probability)",
                out / "misclassified_digits.png", probs)

    print(f"Selected epoch {best['epoch']} | Validation accuracy {val_acc:.2%}")
    print(f"Test loss {loss:.6f} | Test accuracy {acc:.2%} | Macro F1 {f1.mean():.4f}")
    print(f"Correct {counts.trace():,} | Errors {len(errors):,} | Total {len(y):,}")
    print("Digit   Precision   Recall      F1   Support")
    for i in range(10):
        print(f"{i:5d}   {precision[i]:9.2%}   {recall[i]:6.2%}   {f1[i]:.3f}   {support[i]:6d}")

    # Exclude correct predictions before ranking the most frequent errors.
    mistakes = counts.copy()
    np.fill_diagonal(mistakes, 0)
    for index in np.argsort(-mistakes.ravel(), kind="stable")[:3]:
        i, j = np.unravel_index(index, mistakes.shape)
        if mistakes[i, j]:
            print(f"Actual {i} predicted as {j}: {mistakes[i, j]} images")
    return summary, counts


if __name__ == "__main__":
    run_evaluation()
