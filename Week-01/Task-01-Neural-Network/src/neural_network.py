"""A fully connected digit classifier with one ReLU hidden layer."""

import numpy as np


def initialize_parameters(
    input_size: int = 784,
    hidden_size: int = 128,
    output_size: int = 10,
    seed: int = 42,
    dtype=np.float32,
) -> dict[str, np.ndarray]:
    """Create the trainable arrays. Use float64 for numerical gradient checks."""
    if min(input_size, hidden_size) < 1 or output_size < 2:
        raise ValueError("Use positive layer sizes and at least two output classes.")
    if np.dtype(dtype) not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("Use float32 or float64 for the network parameters.")

    rng = np.random.default_rng(seed)

    # He scaling for ReLU. The output layer produces linear scores.
    W1 = rng.normal(0, np.sqrt(2 / input_size), (input_size, hidden_size))
    W2 = rng.normal(0, np.sqrt(1 / hidden_size), (hidden_size, output_size))
    return {
        "W1": W1.astype(dtype),
        "b1": np.zeros((1, hidden_size), dtype=dtype),
        "W2": W2.astype(dtype),
        "b2": np.zeros((1, output_size), dtype=dtype),
    }


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(z, 0)


def _shift_logits(logits: np.ndarray) -> np.ndarray:
    """Set each row's largest score to zero before taking exponentials."""
    if logits.ndim != 2 or 0 in logits.shape:
        raise ValueError("Expected a nonempty matrix of class scores.")
    if not np.issubdtype(logits.dtype, np.floating):
        logits = logits.astype(np.float64)
    return logits - logits.max(axis=1, keepdims=True)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Convert each image's class scores into a probability distribution."""
    exp_scores = np.exp(_shift_logits(logits))
    return exp_scores / exp_scores.sum(axis=1, keepdims=True)


def forward(X: np.ndarray, params: dict) -> dict[str, np.ndarray]:
    """Keep the intermediate values needed for loss and backpropagation."""
    if X.ndim != 2 or len(X) == 0 or X.shape[1] != params["W1"].shape[0]:
        raise ValueError("Expected a nonempty batch with one row per flattened image.")

    Z1 = X @ params["W1"] + params["b1"]
    A1 = relu(Z1)
    Z2 = A1 @ params["W2"] + params["b2"]
    return {"X": X, "Z1": Z1, "A1": A1, "Z2": Z2, "probs": softmax(Z2)}


def _check_targets(scores: np.ndarray, Y: np.ndarray) -> None:
    if Y.shape != scores.shape or Y.ndim != 2:
        raise ValueError("Pass one-hot targets with the same shape as the scores.")
    if not np.all((Y == 0) | (Y == 1)) or not np.all(Y.sum(axis=1) == 1):
        raise ValueError("Each target row must contain exactly one 1 and otherwise zeros.")


def cross_entropy(logits: np.ndarray, Y: np.ndarray) -> float:
    """Mean categorical cross-entropy from raw scores and one-hot labels."""
    _check_targets(logits, Y)
    shifted = _shift_logits(logits)
    # Compute log probabilities directly. A tiny probability can round to zero.
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return float(-np.sum(Y * log_probs, axis=1).mean())


def predict(X: np.ndarray, params: dict) -> np.ndarray:
    """Return the most likely digit for each row of X."""
    return forward(X, params)["probs"].argmax(axis=1)


def accuracy(probs: np.ndarray, y: np.ndarray) -> float:
    """Fraction of correct predictions, using integer labels."""
    if probs.ndim != 2 or not len(probs) or y.shape != (len(probs),):
        raise ValueError("Expected a probability matrix and one digit per image.")
    return float(np.mean(probs.argmax(axis=1) == y))


def backward(cache: dict, Y: np.ndarray, params: dict) -> dict[str, np.ndarray]:
    """Differentiate the mean batch loss using the current forward pass."""
    _check_targets(cache["probs"], Y)

    # Average once here. All earlier layers inherit this factor.
    dZ2 = (cache["probs"] - Y) / len(Y)
    dW2 = cache["A1"].T @ dZ2
    db2 = dZ2.sum(axis=0, keepdims=True)

    dA1 = dZ2 @ params["W2"].T
    # Use zero as the derivative at the ReLU corner.
    dZ1 = dA1 * (cache["Z1"] > 0)
    dW1 = cache["X"].T @ dZ1
    db1 = dZ1.sum(axis=0, keepdims=True)

    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def update_parameters(params: dict, grads: dict, learning_rate: float) -> None:
    """Take one gradient descent step in place."""
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("The learning rate must be finite and positive.")

    # Check the entire step before changing any weights.
    for name, value in params.items():
        if grads[name].shape != value.shape:
            raise ValueError(f"Incorrect gradient shape for {name}.")
        if not np.isfinite(grads[name]).all():
            raise FloatingPointError(f"Non-finite gradient for {name}.")

    for name in params:
        params[name] -= learning_rate * grads[name]
