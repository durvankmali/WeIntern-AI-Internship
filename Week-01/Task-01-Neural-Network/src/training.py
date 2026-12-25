"""Mini-batch gradient descent for the NumPy digit classifier."""

from time import perf_counter

import numpy as np

from .neural_network import (
    backward,
    cross_entropy,
    forward,
    initialize_parameters,
    update_parameters,
)


def _positive_int(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def _check_data(X, Y, name):
    if X.ndim != 2 or Y.ndim != 2 or len(X) == 0 or len(X) != len(Y):
        raise ValueError(f"{name} needs matching, nonempty feature and target matrices.")
    if not np.issubdtype(X.dtype, np.floating) or not np.isfinite(X).all():
        raise ValueError(f"{name} features must be finite floats. Use prepare_images first.")
    if not np.all((Y == 0) | (Y == 1)) or not np.all(Y.sum(axis=1) == 1):
        raise ValueError(f"{name} targets must be one-hot encoded.")


def mini_batches(X, Y, batch_size, rng):
    """Visit every training row once, including the last partial batch."""
    _positive_int("batch_size", batch_size)
    if len(X) != len(Y) or not len(X):
        raise ValueError("Provide one target per training example.")

    # Shuffle row numbers so we only copy one batch of images at a time.
    order = rng.permutation(len(X))
    for start in range(0, len(X), batch_size):
        rows = order[start:start + batch_size]
        yield X[rows], Y[rows]


def evaluate(X, Y, params, batch_size=1024):
    """Return mean loss and accuracy as a fraction, without changing the model."""
    _positive_int("batch_size", batch_size)
    if not len(X) or len(X) != len(Y):
        raise ValueError("Evaluation needs matching, nonempty inputs and targets.")

    total_loss = 0.0
    correct = 0
    for start in range(0, len(X), batch_size):
        end = start + batch_size
        targets = Y[start:end]
        cache = forward(X[start:end], params)

        # cross_entropy returns a mean. A short batch should count less.
        total_loss += len(targets) * cross_entropy(cache["Z2"], targets)
        predicted = cache["probs"].argmax(axis=1)
        correct += np.count_nonzero(predicted == targets.argmax(axis=1))

    if not np.isfinite(total_loss):
        raise FloatingPointError("Loss is not finite. Check inputs and learning rate.")
    return total_loss / len(X), int(correct) / len(X)


def train_model(
    X_train,
    Y_train,
    X_val,
    Y_val,
    *,
    hidden_size=128,
    epochs=10,
    batch_size=128,
    learning_rate=0.1,
    seed=42,
    verbose=True,
):
    """Train from scratch and return (lowest-validation-loss parameters, history).

    Pass flattened, normalized images and one-hot targets. Each history row
    describes the model at the end of that epoch. Accuracies range from 0 to 1.
    """
    _positive_int("epochs", epochs)
    _positive_int("batch_size", batch_size)
    _positive_int("hidden_size", hidden_size)
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive.")

    _check_data(X_train, Y_train, "Training")
    _check_data(X_val, Y_val, "Validation")
    if X_train.shape[1] != X_val.shape[1] or Y_train.shape[1] != Y_val.shape[1]:
        raise ValueError("Training and validation must use the same features and classes.")

    params = initialize_parameters(
        input_size=X_train.shape[1],
        hidden_size=hidden_size,
        output_size=Y_train.shape[1],
        seed=seed,
    )
    # Keep this generator alive so each epoch gets a different, repeatable order.
    rng = np.random.default_rng(seed)
    history = []
    best_loss = np.inf
    best_params = None

    for epoch in range(1, epochs + 1):
        start = perf_counter()
        for X_batch, Y_batch in mini_batches(X_train, Y_train, batch_size, rng):
            cache = forward(X_batch, params)
            grads = backward(cache, Y_batch, params)
            update_parameters(params, grads, learning_rate)

        # Use the same weights for both measurements, after the last update.
        train_loss, train_acc = evaluate(X_train, Y_train, params)
        val_loss, val_acc = evaluate(X_val, Y_val, params)

        if val_loss < best_loss:
            best_loss = val_loss
            # Updates happen in place, so saving just the dictionary would lose this epoch.
            best_params = {name: value.copy() for name, value in params.items()}

        seconds = perf_counter() - start
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "seconds": seconds,
        })

        if verbose:
            print(
                f"Epoch {epoch:2d}/{epochs} | "
                f"train {train_loss:.4f} ({train_acc:.2%}) | "
                f"val {val_loss:.4f} ({val_acc:.2%}) | {seconds:.1f}s"
            )

    return best_params, history
