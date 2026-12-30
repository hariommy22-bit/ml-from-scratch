"""K-means clustering with k-means++ seeding."""
from __future__ import annotations

import random


def _sq_dist(a, b) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b))


class KMeans:
    def __init__(self, n_clusters: int = 2, max_iter: int = 100, n_init: int = 3, seed: int = 0):
        if n_clusters < 1:
            raise ValueError("n_clusters must be >= 1")
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.n_init = n_init
        self.seed = seed
        self.labels_: list[int] = []
        self.cluster_centers_: list[list[float]] = []
        self.inertia_: float = 0.0

    def fit(self, X):
        if not X:
            raise ValueError("X is empty")
        best = None
        for run in range(self.n_init):
            rng = random.Random(self.seed + run)
            centers = self._init_centers(X, rng)
            for _ in range(self.max_iter):
                labels = self._assign(X, centers)
                new_centers = self._update(X, labels, centers)
                if new_centers == centers:
                    break
                centers = new_centers
            labels = self._assign(X, centers)
            inertia = sum(_sq_dist(row, centers[label]) for row, label in zip(X, labels))
            if best is None or inertia < best[0]:
                best = (inertia, labels, centers)
        self.inertia_, self.labels_, self.cluster_centers_ = best
        return self

    def _init_centers(self, X, rng):
        centers = [list(X[rng.randrange(len(X))])]
        while len(centers) < self.n_clusters:
            weights = [min(_sq_dist(row, c) for c in centers) for row in X]
            total = sum(weights)
            if total == 0.0:
                centers.append(list(X[rng.randrange(len(X))]))
                continue
            target = rng.random() * total
            acc = 0.0
            for row, weight in zip(X, weights):
                acc += weight
                if acc >= target:
                    centers.append(list(row))
                    break
        return centers

    def _assign(self, X, centers):
        return [min(range(len(centers)), key=lambda c: _sq_dist(row, centers[c])) for row in X]

    def _update(self, X, labels, centers):
        d = len(X[0])
        updated = []
        for c in range(len(centers)):
            members = [row for row, label in zip(X, labels) if label == c]
            if not members:
                updated.append(list(centers[c]))
            else:
                updated.append([sum(row[j] for row in members) / len(members) for j in range(d)])
        return updated

    def predict(self, X):
        if not self.cluster_centers_:
            raise ValueError("Model is not fitted yet")
        return self._assign(X, self.cluster_centers_)
