"""Metrics, data splitting and feature scaling helpers."""
from __future__ import annotations

import math
import random


def accuracy_score(y_true, y_pred) -> float:
    if not y_true:
        raise ValueError("y_true is empty")
    return sum(int(t == p) for t, p in zip(y_true, y_pred)) / len(y_true)


def confusion_matrix(y_true, y_pred) -> list[list[int]]:
    """Return [[tn, fp], [fn, tp]] for binary labels 0 and 1."""
    tn = fp = fn = tp = 0
    for t, p in zip(y_true, y_pred):
        if t == 1 and p == 1:
            tp += 1
        elif t == 1:
            fn += 1
        elif p == 1:
            fp += 1
        else:
            tn += 1
    return [[tn, fp], [fn, tp]]


def precision_recall_f1(y_true, y_pred) -> tuple[float, float, float]:
    (_, fp), (fn, tp) = confusion_matrix(y_true, y_pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def mean_squared_error(y_true, y_pred) -> float:
    return sum((t - p) ** 2 for t, p in zip(y_true, y_pred)) / len(y_true)


def r2_score(y_true, y_pred) -> float:
    mean = sum(y_true) / len(y_true)
    ss_res = sum((t - p) ** 2 for t, p in zip(y_true, y_pred))
    ss_tot = sum((t - mean) ** 2 for t in y_true)
    return 1.0 - ss_res / ss_tot if ss_tot else 0.0


def train_test_split(X, y, test_size: float = 0.2, seed: int = 42, shuffle: bool = True):
    """Split rows into train and test sets. Returns X_train, X_test, y_train, y_test."""
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be between 0 and 1")
    indices = list(range(len(X)))
    if shuffle:
        random.Random(seed).shuffle(indices)
    cut = int(round(len(X) * (1 - test_size)))
    train, test = indices[:cut], indices[cut:]
    return [X[i] for i in train], [X[i] for i in test], [y[i] for i in train], [y[i] for i in test]


class StandardScaler:
    """Scale each feature to zero mean and unit variance."""

    def fit(self, X):
        if not X:
            raise ValueError("X is empty")
        n, d = len(X), len(X[0])
        self.means_ = [sum(row[j] for row in X) / n for j in range(d)]
        self.stds_ = []
        for j in range(d):
            variance = sum((row[j] - self.means_[j]) ** 2 for row in X) / n
            self.stds_.append(math.sqrt(variance) or 1.0)
        return self

    def transform(self, X):
        return [
            [(row[j] - self.means_[j]) / self.stds_[j] for j in range(len(self.means_))]
            for row in X
        ]

    def fit_transform(self, X):
        return self.fit(X).transform(X)
