import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml import (
    DecisionTreeClassifier,
    KMeans,
    KNNClassifier,
    KNNRegressor,
    LinearRegression,
    LogisticRegression,
)
from ml.metrics import (
    StandardScaler,
    accuracy_score,
    confusion_matrix,
    mean_squared_error,
    precision_recall_f1,
    r2_score,
    train_test_split,
)


def blobs():
    X = [[0.0, 0.0], [0.2, 0.1], [-0.1, 0.2], [0.3, -0.2],
         [5.0, 5.0], [5.2, 4.9], [4.8, 5.1], [5.1, 5.3]]
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    return X, y


class MetricsTest(unittest.TestCase):
    def test_accuracy_and_confusion(self):
        self.assertAlmostEqual(accuracy_score([1, 0, 1], [1, 1, 0]), 1 / 3)
        self.assertEqual(confusion_matrix([1, 1, 0, 0, 1], [1, 0, 0, 1, 1]), [[1, 1], [1, 2]])

    def test_precision_recall_f1(self):
        precision, recall, f1 = precision_recall_f1([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
        self.assertAlmostEqual(precision, 2 / 3)
        self.assertAlmostEqual(recall, 2 / 3)
        self.assertAlmostEqual(f1, 2 / 3)

    def test_regression_metrics(self):
        self.assertAlmostEqual(mean_squared_error([1, 2, 3], [1, 2, 5]), 4 / 3)
        self.assertGreater(r2_score([3, -0.5, 2, 7], [2.5, 0.0, 2, 8]), 0.94)

    def test_split_and_scaler(self):
        X, y = blobs()
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, seed=1)
        self.assertEqual((len(X_tr), len(X_te)), (6, 2))
        self.assertEqual(sorted(y_tr + y_te), sorted(y))
        scaled = StandardScaler().fit_transform(X_tr)
        for j in range(len(scaled[0])):
            self.assertAlmostEqual(sum(row[j] for row in scaled) / len(scaled), 0.0, places=9)


class LinearRegressionTest(unittest.TestCase):
    def test_exact_line(self):
        X = [[0.0], [1.0], [2.0], [3.0]]
        y = [3 * x[0] - 2 for x in X]
        model = LinearRegression().fit(X, y)
        self.assertAlmostEqual(model.coef_[0], 3.0)
        self.assertAlmostEqual(model.intercept_, -2.0)
        for pred, target in zip(model.predict(X), y):
            self.assertAlmostEqual(pred, target)

    def test_multiple_features(self):
        X = [[1.0, 2.0], [2.0, 1.0], [3.0, 4.0], [4.0, 3.0], [5.0, 7.0]]
        y = [2 * a - 3 * b + 1 for a, b in X]
        model = LinearRegression().fit(X, y)
        self.assertAlmostEqual(model.coef_[0], 2.0)
        self.assertAlmostEqual(model.coef_[1], -3.0)
        self.assertAlmostEqual(model.intercept_, 1.0)


class LogisticRegressionTest(unittest.TestCase):
    def test_separates_blobs(self):
        X, y = blobs()
        model = LogisticRegression(lr=0.2, epochs=400).fit(X, y)
        self.assertEqual(accuracy_score(y, model.predict(X)), 1.0)
        probs = model.predict_proba(X)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in probs))

    def test_without_standardization(self):
        X = [[0.0, 0.0], [0.1, 0.0], [10.0, 10.0], [10.1, 10.0]]
        y = [0, 0, 1, 1]
        model = LogisticRegression(lr=0.05, epochs=1000).fit(X, y, standardize=False)
        self.assertEqual(model.predict(X), y)


class KNNTest(unittest.TestCase):
    def test_classifier(self):
        X, y = blobs()
        model = KNNClassifier(k=3).fit(X, y)
        self.assertEqual(model.predict([[0.1, 0.1], [5.0, 5.0]]), [0, 1])

    def test_regressor(self):
        X = [[0.0], [1.0], [2.0], [3.0]]
        y = [0.0, 1.0, 2.0, 3.0]
        pred = KNNRegressor(k=2).fit(X, y).predict([[0.5]])
        self.assertAlmostEqual(pred[0], 0.5)


class KMeansTest(unittest.TestCase):
    def test_finds_three_clusters(self):
        X = [[0.0, 0.0], [0.1, 0.0], [-0.1, 0.0],
             [10.0, 0.0], [10.1, 0.0], [9.9, 0.0],
             [0.0, 10.0], [0.0, 10.1], [0.0, 9.9]]
        model = KMeans(n_clusters=3, seed=0).fit(X)
        self.assertEqual(len(set(model.labels_)), 3)
        self.assertLess(model.inertia_, 0.1)
        self.assertEqual(model.labels_[0], model.labels_[1])
        self.assertNotEqual(model.labels_[0], model.labels_[3])
        self.assertEqual(len(model.predict(X)), len(X))


class DecisionTreeTest(unittest.TestCase):
    def test_box_needs_depth_four(self):
        # Positive samples sit in the middle 3x3 of a 5x5 grid: a box, not a half-plane.
        grid = [0.0, 0.25, 0.5, 0.75, 1.0]
        X = [[a, b] for a in grid for b in grid]
        y = [1 if (a - 0.5) ** 2 + (b - 0.5) ** 2 <= 0.13 else 0 for a, b in X]
        shallow = DecisionTreeClassifier(max_depth=1).fit(X, y)
        self.assertLess(accuracy_score(y, shallow.predict(X)), 1.0)
        deep = DecisionTreeClassifier(max_depth=4).fit(X, y)
        self.assertEqual(accuracy_score(y, deep.predict(X)), 1.0)

    def test_linearly_separable(self):
        X, y = blobs()
        tree = DecisionTreeClassifier(max_depth=2).fit(X, y)
        self.assertEqual(tree.predict([[0.0, 0.0], [5.0, 5.0]]), [0, 1])


if __name__ == "__main__":
    unittest.main()
