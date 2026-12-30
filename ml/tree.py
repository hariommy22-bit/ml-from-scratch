"""Decision tree classifier using Gini impurity."""
from __future__ import annotations

from collections import Counter


def _gini(labels) -> float:
    total = len(labels)
    if total == 0:
        return 0.0
    counts = Counter(labels)
    return 1.0 - sum((count / total) ** 2 for count in counts.values())


class _Node:
    __slots__ = ("feature", "threshold", "left", "right", "value")

    def __init__(self, value=None, feature=None, threshold=None, left=None, right=None):
        self.value = value
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right

    def is_leaf(self) -> bool:
        return self.feature is None


class DecisionTreeClassifier:
    """Classification tree. Splits have the form x[feature] <= threshold."""

    def __init__(self, max_depth: int = 5, min_samples_split: int = 2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split

    def fit(self, X, y):
        if len(X) != len(y) or not X:
            raise ValueError("X and y must be non-empty and have the same length")
        self.n_features_ = len(X[0])
        self.root_ = self._build([list(row) for row in X], list(y), depth=0)
        return self

    @staticmethod
    def _leaf(y):
        return _Node(value=Counter(y).most_common(1)[0][0])

    def _build(self, X, y, depth):
        if depth >= self.max_depth or len(y) < self.min_samples_split or len(set(y)) == 1:
            return self._leaf(y)
        parent = _gini(y)
        best_gain, best = 0.0, None
        n = len(y)
        for feature in range(self.n_features_):
            values = sorted({row[feature] for row in X})
            for low, high in zip(values, values[1:]):
                threshold = (low + high) / 2
                left_y = [target for row, target in zip(X, y) if row[feature] <= threshold]
                right_y = [target for row, target in zip(X, y) if row[feature] > threshold]
                gain = parent - (len(left_y) / n) * _gini(left_y) - (len(right_y) / n) * _gini(right_y)
                if gain > best_gain + 1e-12:
                    best_gain, best = gain, (feature, threshold)
        if best is None:
            return self._leaf(y)
        feature, threshold = best
        left_X = [row for row in X if row[feature] <= threshold]
        left_y = [target for row, target in zip(X, y) if row[feature] <= threshold]
        right_X = [row for row in X if row[feature] > threshold]
        right_y = [target for row, target in zip(X, y) if row[feature] > threshold]
        return _Node(
            feature=feature,
            threshold=threshold,
            left=self._build(left_X, left_y, depth + 1),
            right=self._build(right_X, right_y, depth + 1),
        )

    @staticmethod
    def _predict_one(row, node):
        while not node.is_leaf():
            node = node.left if row[node.feature] <= node.threshold else node.right
        return node.value

    def predict(self, X):
        if not hasattr(self, "root_"):
            raise ValueError("Model is not fitted yet")
        return [self._predict_one(row, self.root_) for row in X]
