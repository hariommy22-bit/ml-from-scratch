"""Run every algorithm on small synthetic datasets and print a score table."""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml import (
    DecisionTreeClassifier,
    KMeans,
    KNNClassifier,
    LinearRegression,
    LogisticRegression,
)
from ml.metrics import accuracy_score, r2_score, train_test_split


def make_blobs(n_per_class: int = 60, seed: int = 1):
    rng = random.Random(seed)
    X, y = [], []
    for label, (cx, cy) in enumerate([(1.0, 1.0), (4.0, 4.0)]):
        for _ in range(n_per_class):
            X.append([cx + rng.gauss(0, 0.7), cy + rng.gauss(0, 0.7)])
            y.append(label)
    return X, y


def main() -> None:
    X, y = make_blobs()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, seed=3)

    print("Classification on two Gaussian blobs (120 samples)")
    print("-" * 52)
    for name, model in [
        ("LogisticRegression", LogisticRegression(lr=0.1, epochs=400)),
        ("KNNClassifier(k=3)", KNNClassifier(k=3)),
        ("DecisionTreeClassifier", DecisionTreeClassifier(max_depth=3)),
    ]:
        model.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, model.predict(X_te))
        print(f"{name:<26} accuracy = {acc:.3f}")

    print()
    print("Linear regression on y = 2x + 1 + noise")
    print("-" * 52)
    rng = random.Random(5)
    xs = [[rng.uniform(-5, 5)] for _ in range(80)]
    ys = [2 * row[0] + 1 + rng.gauss(0, 0.5) for row in xs]
    x_tr, x_te, y_tr, y_te = train_test_split(xs, ys, test_size=0.25, seed=2)
    reg = LinearRegression().fit(x_tr, y_tr)
    print(f"coef = {reg.coef_[0]:.3f}, intercept = {reg.intercept_:.3f}, R2 = {r2_score(y_te, reg.predict(x_te)):.3f}")

    print()
    print("KMeans on three well-separated clusters")
    print("-" * 52)
    rng = random.Random(9)
    points = []
    for cx, cy in [(0.0, 0.0), (10.0, 0.0), (5.0, 9.0)]:
        points.extend([[cx + rng.gauss(0, 0.3), cy + rng.gauss(0, 0.3)] for _ in range(30)])
    km = KMeans(n_clusters=3, seed=1).fit(points)
    print(f"inertia = {km.inertia_:.4f}, cluster sizes = {[km.labels_.count(c) for c in range(3)]}")


if __name__ == "__main__":
    main()
