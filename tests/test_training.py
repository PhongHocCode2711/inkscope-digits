import unittest

import numpy as np
import train


class TrainingTests(unittest.TestCase):
    def test_backprop_matches_central_differences_in_all_layers(self):
        rng = np.random.default_rng(5)
        x = rng.random((4, 64))
        labels = np.array([3, 2, 1, 0])
        weights = train.init(rng, 5)

        def loss():
            probs = train.forward(x, weights)[1]
            return -np.log(probs[np.arange(4), labels]).mean()

        for weight, grad in zip(weights, train.gradients(x, labels, weights)):
            for i in range(weight.size):
                epsilon = 1e-5
                saved = weight.flat[i]
                weight.flat[i] = saved + epsilon
                plus = loss()
                weight.flat[i] = saved - epsilon
                minus = loss()
                weight.flat[i] = saved
                self.assertAlmostEqual((plus - minus) / (2 * epsilon), grad.flat[i], places=7)

    def test_stable_softmax(self):
        weights = train.init(np.random.default_rng(13))
        weights[3][0] = 5000
        probs = train.forward(np.ones((2, 64)), weights)[1]
        np.testing.assert_array_equal(probs[:, 0], [1, 1])
        np.testing.assert_allclose(probs.sum(axis=1), 1)

    def test_metrics_include_unpredicted_classes(self):
        actual = np.arange(10)
        predicted = np.array([0] * 10)
        stats = train.report(actual, predicted)
        self.assertEqual(stats["correct"], 1)
        self.assertEqual(stats["confusion"][9][0], 1)
        self.assertAlmostEqual(stats["macroF1"], 2 / 110, places=6)
