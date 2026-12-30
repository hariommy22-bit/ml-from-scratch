"""K-nearest neighbours classifier and regressor (Euclidean distance)."""
from __future__ import annotations

import math
from collections import Counter


def _distance(a, b) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


class KNNClassifier:
    def __init__(self, k: int = 3):
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = k

    def fit(self, X, y):
        if len(X) != len(y) or not X:
            raise ValueError("X and y must be non-empty and have the same length")
        self.X_ = [list(row) for row in X]
        self.y_ = list(y)
        return self

    def _neighbours(self, row):
        ordered = sorted(range(len(self.X_)), key=lambda i: _distance(row, self.X_[i]))
        return ordered[: self.k]

    def predict(self, X):
        result = []
        for row in X:
            votes = Counter(self.y_[i] for i in self._neighbours(row))
            result.append(votes.most_common(1)[0][0])
        return result


class KNNRegressor:
    def __init__(self, k: int = 3):
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = k

    def fit(self, X, y):
        if len(X) != len(y) or not X:
            raise ValueError("X and y must be non-empty and have the same length")
        self.X_ = [list(row) for row in X]
        self.y_ = list(y)
        return self

    def predict(self, X):
        result = []
        for row in X:
            ordered = sorted(range(len(self.X_)), key=lambda i: _distance(row, self.X_[i]))[: self.k]
            result.append(sum(self.y_[i] for i in ordered) / self.k)
        return result
