"""Binary logistic regression trained with gradient descent."""
from __future__ import annotations

import math


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


class LogisticRegression:
    """Binary classifier. Features are standardised during fit by default."""

    def __init__(self, lr: float = 0.1, epochs: int = 500, l2: float = 0.0):
        self.lr, self.epochs, self.l2 = lr, epochs, l2
        self.weights_: list[float] = []
        self.bias_: float = 0.0
        self.means_: list[float] | None = None
        self.stds_: list[float] | None = None

    def fit(self, X, y, standardize: bool = True):
        if len(X) != len(y) or not X:
            raise ValueError("X and y must be non-empty and have the same length")
        if standardize:
            n, d = len(X), len(X[0])
            self.means_ = [sum(row[j] for row in X) / n for j in range(d)]
            self.stds_ = []
            for j in range(d):
                variance = sum((row[j] - self.means_[j]) ** 2 for row in X) / n
                self.stds_.append(math.sqrt(variance) or 1.0)
            X = self._scale(X)
        else:
            self.means_ = self.stds_ = None
        n, d = len(X), len(X[0])
        self.weights_ = [0.0] * d
        self.bias_ = 0.0
        for _ in range(self.epochs):
            grad_w = [0.0] * d
            grad_b = 0.0
            for row, target in zip(X, y):
                error = self._raw_prob(row) - target
                grad_b += error
                for j in range(d):
                    grad_w[j] += error * row[j]
            self.bias_ -= self.lr * grad_b / n
            for j in range(d):
                self.weights_[j] -= self.lr * (grad_w[j] / n + self.l2 * self.weights_[j])
        return self

    def _scale(self, X):
        return [
            [(row[j] - self.means_[j]) / self.stds_[j] for j in range(len(self.means_))]
            for row in X
        ]

    def _raw_prob(self, row) -> float:
        return _sigmoid(self.bias_ + sum(w * x for w, x in zip(self.weights_, row)))

    def predict_proba(self, X) -> list[float]:
        if not self.weights_:
            raise ValueError("Model is not fitted yet")
        if self.means_ is not None:
            X = self._scale(X)
        return [self._raw_prob(row) for row in X]

    def predict(self, X, threshold: float = 0.5) -> list[int]:
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]
