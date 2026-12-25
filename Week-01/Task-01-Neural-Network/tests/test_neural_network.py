"""Run from Task-01-Neural-Network with python -m unittest discover -s tests -v."""

import csv
import gzip
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src import neural_network as nn
from src.evaluation import confusion_matrix, per_class_metrics
from src.mnist_loader import load_images, load_labels
from src.preprocessing import one_hot_encode, prepare_images, split_train_validation
from src.training import evaluate, mini_batches, train_model


class TestMNISTLoader(unittest.TestCase):
    def setUp(self):
        # A tiny IDX file exercises the real parser without downloading MNIST.
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "example.gz"

    def write_idx(self, header, data):
        self.path.write_bytes(gzip.compress(header + data))

    def test_image_order_and_shape(self):
        images = np.zeros((2, 28, 28), dtype=np.uint8)
        images[1, 4, 9] = 255
        self.write_idx(struct.pack(">IIII", 2051, 2, 28, 28), images.tobytes())
        loaded = load_images(self.path)
        self.assertEqual(loaded.dtype, np.uint8)
        np.testing.assert_array_equal(loaded, images)

    def test_label_order(self):
        self.write_idx(struct.pack(">II", 2049, 3), bytes([7, 0, 2]))
        np.testing.assert_array_equal(load_labels(self.path), [7, 0, 2])

    def test_truncated_image(self):
        self.write_idx(struct.pack(">IIII", 2051, 1, 28, 28), bytes(783))
        with self.assertRaises(ValueError):
            load_images(self.path)

    def test_invalid_label_header_or_digit(self):
        for magic, digit in [(2051, 4), (2049, 10)]:
            with self.subTest(magic=magic, digit=digit):
                self.write_idx(struct.pack(">II", magic, 1), bytes([digit]))
                with self.assertRaises(ValueError):
                    load_labels(self.path)


class TestPreprocessing(unittest.TestCase):
    def test_split_is_disjoint_repeatable_and_aligned(self):
        # Each row stores its own ID, so a misplaced label is easy to spot.
        X = np.arange(40).reshape(-1, 1)
        y = X[:, 0] % 10
        split = split_train_validation(X, y, validation_size=8, seed=42)
        again = split_train_validation(X, y, validation_size=8, seed=42)
        for a, b in zip(split, again):
            np.testing.assert_array_equal(a, b)

        train, labels, val, targets = split
        self.assertEqual((len(train), len(val)), (32, 8))
        self.assertEqual(np.intersect1d(train, val).size, 0)
        np.testing.assert_array_equal(np.sort(np.r_[train[:, 0], val[:, 0]]), X[:, 0])
        np.testing.assert_array_equal(train[:, 0] % 10, labels)
        np.testing.assert_array_equal(val[:, 0] % 10, targets)

    def test_flatten_and_scale_read_only_images(self):
        raw = np.zeros((2, 28, 28), dtype=np.uint8)
        raw[1, 1, :3] = [0, 204, 255]
        raw.flags.writeable = False
        X = prepare_images(raw)
        self.assertEqual(X.shape, (2, 784))
        self.assertEqual(X.dtype, np.float32)
        np.testing.assert_allclose(X[1, 28:31], [0, 0.8, 1])
        self.assertTrue(np.all((X >= 0) & (X <= 1)))

    def test_one_hot_keeps_all_ten_columns(self):
        y = np.array([9, 0, 9, 3])
        Y = one_hot_encode(y)
        self.assertEqual(Y.shape, (4, 10))
        self.assertEqual(Y.dtype, np.float32)
        np.testing.assert_array_equal(Y, np.eye(10)[y])

    def test_rejects_bad_labels_and_double_scaling(self):
        for labels in ([-1], [10], [2.5]):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                one_hot_encode(np.array(labels))
        with self.assertRaises(TypeError):
            prepare_images(np.zeros((1, 28, 28), dtype=np.float32))


class TestNetwork(unittest.TestCase):
    def test_default_architecture_and_seed(self):
        params = nn.initialize_parameters(seed=42)
        again = nn.initialize_parameters(seed=42)
        shapes = {"W1": (784, 128), "b1": (1, 128), "W2": (128, 10), "b2": (1, 10)}
        self.assertEqual({k: v.shape for k, v in params.items()}, shapes)
        self.assertEqual(sum(v.size for v in params.values()), 101_770)
        for key, value in params.items():
            self.assertEqual(value.dtype, np.float32)
            np.testing.assert_array_equal(value, again[key])
            if key.startswith("b"):
                self.assertFalse(value.any())
            else:
                self.assertGreater(value.std(), 0)

    def test_relu(self):
        np.testing.assert_array_equal(nn.relu(np.array([-2, 0, 3])), [0, 0, 3])

    def test_softmax_is_stable_and_row_wise(self):
        scores = np.array([[2., 1., 0.], [1002., 1001., 1000.], [-900., -900., -900.]])
        probs = nn.softmax(scores)
        self.assertTrue(np.isfinite(probs).all())
        np.testing.assert_allclose(probs.sum(axis=1), 1)
        np.testing.assert_allclose(probs[0], probs[1])
        np.testing.assert_allclose(probs[0], [0.665241, 0.244728, 0.090031], atol=1e-6)
        np.testing.assert_allclose(probs[2], 1 / 3)

    def test_cross_entropy_from_logits(self):
        Y = np.eye(2)
        self.assertAlmostEqual(nn.cross_entropy(np.zeros((2, 2)), Y), np.log(2))
        loss = nn.cross_entropy(np.array([[1000., -1000.]]), Y[1:])
        self.assertAlmostEqual(loss, 2000.0)

    def test_forward_predictions_and_accuracy(self):
        params = {"W1": np.eye(2), "b1": np.array([[1., 0.]]),
                  "W2": np.eye(2), "b2": np.array([[0., 1.]])}
        X = np.array([[-3., 2.], [2., -1.], [2., 0.]])
        cache = nn.forward(X, params)
        np.testing.assert_array_equal(cache["Z2"], [[0, 3], [3, 1], [3, 1]])
        np.testing.assert_array_equal(nn.predict(X, params), [1, 0, 0])
        self.assertAlmostEqual(nn.accuracy(cache["probs"], np.array([1, 0, 1])), 2 / 3)

    def test_all_gradients_by_central_difference(self):
        # Both signs occur in every hidden unit, away from the ReLU corner.
        X = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [1., 1., 1.]])
        Y = np.eye(2)[[0, 1, 1, 0]]
        params = nn.initialize_parameters(3, 4, 2, seed=42, dtype=np.float64)
        params["W1"][:] = [[.4, -.2, .6, -.7], [-.3, .9, -.2, .4], [.5, -.3, -.8, .6]]
        cache = nn.forward(X, params)
        grads = nn.backward(cache, Y, params)
        step = 1e-5
        self.assertGreater(np.abs(cache["Z1"]).min(), step)

        def loss():
            return nn.cross_entropy(nn.forward(X, params)["Z2"], Y)

        for name, values in params.items():
            with self.subTest(parameter=name):
                numerical = np.empty_like(values)
                for index in np.ndindex(values.shape):
                    original = values[index]
                    try:
                        values[index] = original + step
                        plus = loss()
                        values[index] = original - step
                        minus = loss()
                    finally:
                        values[index] = original
                    numerical[index] = (plus - minus) / (2 * step)
                np.testing.assert_allclose(grads[name], numerical, rtol=1e-5, atol=1e-7)

    def test_gradient_descent_direction(self):
        params = {"W1": np.array([[0.8, -0.2]])}
        nn.update_parameters(params, {"W1": np.array([[0.3, -0.5]])}, 0.1)
        np.testing.assert_allclose(params["W1"], [[0.77, -0.15]])

    def test_bad_gradient_leaves_weights_unchanged(self):
        params = nn.initialize_parameters(2, 3, 2)
        before = {key: value.copy() for key, value in params.items()}
        grads = {key: np.ones_like(value) for key, value in params.items()}
        grads["b2"][0, 0] = np.nan
        with self.assertRaises(FloatingPointError):
            nn.update_parameters(params, grads, 0.1)
        for key in params:
            np.testing.assert_array_equal(params[key], before[key])


class TestTraining(unittest.TestCase):
    def test_epoch_includes_last_80_images(self):
        ids = np.arange(50_000)
        batches = list(mini_batches(ids, ids % 10, 128, np.random.default_rng(42)))
        self.assertEqual(len(batches), 391)
        self.assertEqual(len(batches[-1][0]), 80)
        visited = np.concatenate([rows for rows, _ in batches])
        np.testing.assert_array_equal(np.sort(visited), ids)
        for rows, labels in batches:
            np.testing.assert_array_equal(rows % 10, labels)

    def test_evaluation_weights_unequal_batches_by_size(self):
        X = np.eye(5, dtype=np.float32)
        Y = np.eye(2)[[0, 0, 1, 1, 0]]
        params = nn.initialize_parameters(5, 4, 2)
        cache = nn.forward(X, params)
        loss, acc = evaluate(X, Y, params, batch_size=2)
        self.assertAlmostEqual(loss, nn.cross_entropy(cache["Z2"], Y), places=6)
        self.assertAlmostEqual(acc, nn.accuracy(cache["probs"], Y.argmax(axis=1)))

    def test_small_problem_is_learnable_and_repeatable(self):
        # The first feature identifies one class and the second identifies the other.
        X = np.tile(np.eye(2, dtype=np.float32), (12, 1))
        val = np.array([[0.9, 0.1], [0.1, 0.9]], dtype=np.float32)
        Y_val = np.eye(2, dtype=np.float32)
        config = dict(hidden_size=8, epochs=8, batch_size=6, seed=42, verbose=False)
        best, history = train_model(X, X.copy(), val, Y_val, **config)
        again, repeated = train_model(X, X.copy(), val, Y_val, **config)
        self.assertEqual(len(history), 8)
        self.assertLess(history[-1]["train_loss"], history[0]["train_loss"])
        np.testing.assert_array_equal(nn.predict(val, best), [0, 1])
        for key in best:
            np.testing.assert_allclose(best[key], again[key])
        for key in ("train_loss", "val_loss", "train_accuracy", "val_accuracy"):
            np.testing.assert_allclose([r[key] for r in history], [r[key] for r in repeated])

    def test_best_weights_survive_later_updates(self):
        # Deliberately reverse validation targets so the last epoch is worse.
        X = np.tile(np.eye(2, dtype=np.float32), (12, 1))
        val = np.eye(2, dtype=np.float32)
        targets = val[::-1]
        best, history = train_model(X, X.copy(), val, targets, hidden_size=8,
                                    epochs=8, batch_size=6, seed=42, verbose=False)
        minimum = min(row["val_loss"] for row in history)
        self.assertGreater(history[-1]["val_loss"], minimum)
        self.assertAlmostEqual(evaluate(val, targets, best)[0], minimum)


class TestEvaluation(unittest.TestCase):
    def test_confusion_matrix_orientation_and_repeated_pairs(self):
        counts = confusion_matrix([0, 0, 1, 1, 1], [0, 0, 0, 1, 1], 3)
        np.testing.assert_array_equal(counts, [[2, 0, 0], [1, 2, 0], [0, 0, 0]])

    def test_class_metrics_with_missing_class(self):
        counts = np.array([[2, 0, 0], [1, 2, 0], [0, 0, 0]])
        precision, recall, f1, support = per_class_metrics(counts)
        np.testing.assert_allclose(precision, [2/3, 1, 0])
        np.testing.assert_allclose(recall, [1, 2/3, 0])
        np.testing.assert_allclose(f1, [0.8, 0.8, 0])
        np.testing.assert_array_equal(support, [2, 3, 0])

    def test_exported_results_agree(self):
        out = Path(__file__).resolve().parents[1] / "outputs"
        if not (out / "test_metrics.csv").exists():
            self.skipTest("No saved evaluation yet. Run python -m src.evaluation first.")

        def read(name):
            with (out / name).open(newline="", encoding="utf-8-sig") as file:
                return list(csv.DictReader(file))

        summary, = read("test_metrics.csv")
        matrix = read("confusion_matrix.csv")
        digits = read("per_class_metrics.csv")
        history = read("training_history.csv")
        self.assertEqual([int(row["actual/predicted"]) for row in matrix], list(range(10)))
        self.assertEqual([int(row["digit"]) for row in digits], list(range(10)))
        cm = np.array([[int(row[str(i)]) for i in range(10)] for row in matrix])
        self.assertTrue((cm >= 0).all())
        self.assertEqual(cm.sum(), 10_000)
        self.assertEqual(cm.trace(), int(summary["correct"]))
        self.assertEqual(cm.sum() - cm.trace(), int(summary["errors"]))
        self.assertAlmostEqual(cm.trace() / cm.sum(), float(summary["test_accuracy"]))
        self.assertTrue(np.isfinite(float(summary["test_loss"])))
        self.assertGreaterEqual(float(summary["test_loss"]), 0)
        best = min(history, key=lambda row: float(row["val_loss"]))
        self.assertEqual(int(summary["best_epoch"]), int(best["epoch"]))
        scores = per_class_metrics(cm)
        for key, expected in zip(("precision", "recall", "f1", "support"), scores):
            np.testing.assert_allclose([float(row[key]) for row in digits], expected)
        self.assertAlmostEqual(scores[2].mean(), float(summary["macro_f1"]))


if __name__ == "__main__":
    unittest.main()
